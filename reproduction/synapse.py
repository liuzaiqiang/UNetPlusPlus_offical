"""UNet++ 官方 PyTorch 网络的 Synapse 18/12 实验适配；非作者原始 Synapse 实验。"""
import argparse
import csv
import hashlib
import json
import os
import random
import re
import subprocess
import time
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.ndimage import zoom
from torch import nn
from torch.utils.data import Dataset, DataLoader
from nnunet.network_architecture.generic_UNetPlusPlus import Generic_UNetPlusPlus
from nnunet.network_architecture.initialization import InitWeights_He
from nnunet.training.loss_functions.dice_loss import DC_and_CE_loss
from nnunet.training.loss_functions.deep_supervision import MultipleOutputLoss2
from nnunet.evaluation import metrics as author_metrics

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT.joinpath("../../../../data/Synapse").resolve()
ORGANS = ("Aorta", "GB", "KL", "KR", "Liver", "PC", "SP", "SM")
NAMES = ("aorta", "gallbladder", "left kidney", "right kidney",
         "liver", "pancreas", "spleen", "stomach")
FIELDS = ("dice", "hd95", "iou", "assd", "precision", "recall", "specificity", "tp", "fp", "fn", "tn")


def env(key, default, cast=str):
    return cast(os.environ.get(key, default))


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1048576), b""):
            h.update(chunk)
    return h.hexdigest()


def dump(path, value):
    # JSON 中不可定义的指标写 null；CSV 中保留 nan，避免伪造为零。
    def clean(x):
        if isinstance(x, dict):
            return {k: clean(v) for k, v in x.items()}
        if isinstance(x, (tuple, list)):
            return [clean(v) for v in x]
        if isinstance(x, (float, np.floating)):
            return float(x) if np.isfinite(x) else None
        if isinstance(x, np.integer):
            return int(x)
        return x
    path.write_text(json.dumps(clean(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def list_names(path):
    names = path.read_text().splitlines()
    if not names or any(not re.fullmatch(r"[A-Za-z0-9_-]+", x) for x in names) or len(set(names)) != len(names):
        raise ValueError(f"Invalid or duplicate manifest entries: {path}")
    return names


def manifests(c, check_train=True):
    # 使用公共清单，不生成随机划分；按患者 ID 检查泄漏。
    ld = Path(c["list_dir"])
    train, test = list_names(ld / "train.txt"), list_names(ld / "test_vol.txt")
    def patient(x):
        m = re.match(r"^(case\d+)(?:_|$)", x)
        if not m:
            raise ValueError(f"Unexpected Synapse identifier: {x}")
        return m.group(1)
    a, b = set(map(patient, train)), set(map(patient, test))
    if len(a) != 18 or len(b) != 12 or len(test) != 12 or a & b or any(x != patient(x) for x in test):
        raise ValueError(f"Expected 18 disjoint train / 12 test cases; got {a}, {b}, overlap={a & b}")
    groups = [(test, Path(c["volume_path"]), ".npy.h5")]
    if check_train:
        groups.append((train, Path(c["root_path"]), ".npz"))
    for names, directory, suffix in groups:
        for name in names:
            p = directory / (name + suffix)
            if not p.is_file() or p.stat().st_size == 0:
                raise FileNotFoundError(p)
    return train, test


def checked(image, label, ndim):
    if image.shape != label.shape or image.ndim != ndim or not np.isfinite(image).all():
        raise ValueError("Invalid image/label shape or nonfinite image")
    if not np.isfinite(label).all() or not np.isin(label, np.arange(9)).all():
        raise ValueError("Synapse labels must be integer class IDs 0..8")
    return image.astype(np.float32, copy=False), label.astype(np.uint8, copy=False)


def resize(x, shape, order):
    if x.shape == tuple(shape):
        return x
    return zoom(x, [n / o for n, o in zip(shape, x.shape)], order=order)


class Slices(Dataset):
    def __init__(self, names, c):
        self.names, self.c = names, c

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        path = Path(self.c["root_path"]) / (self.names[idx] + ".npz")
        # NPZ/HDF5 必须显式关闭；不让 worker 长期占用文件描述符。
        with np.load(path, allow_pickle=False) as f:
            x, y = checked(f["image"], f["label"], 2)
        if random.random() > 0.5:
            k, axis = np.random.randint(4), np.random.randint(2)
            x, y = np.flip(np.rot90(x, k), axis), np.flip(np.rot90(y, k), axis)
        elif random.random() > 0.5:
            from scipy.ndimage import rotate
            angle = np.random.randint(-20, 20)
            x, y = rotate(x, angle, order=0, reshape=False), rotate(y, angle, order=0, reshape=False)
        shape = (self.c["img_size"],) * 2
        return (torch.from_numpy(np.ascontiguousarray(resize(x, shape, 3), dtype=np.float32))[None],
                torch.from_numpy(np.ascontiguousarray(resize(y, shape, 0), dtype=np.int64)))


def make_model(c):
    # 直接调用原作者类。forward 固定引用六级编码节点和五级嵌套解码，
    # 因此保留 5 次下采样及作者 TrainerV2 的卷积下采样/转置卷积上采样。
    return Generic_UNetPlusPlus(
        1, c["base_features"], 9, 5, 2, 2, nn.Conv2d, nn.InstanceNorm2d,
        {"eps": 1e-5, "affine": True}, nn.Dropout2d, {"p": 0, "inplace": True},
        nn.LeakyReLU, {"negative_slope": 1e-2, "inplace": True}, True, False,
        lambda x: x, InitWeights_He(1e-2), [(2, 2)] * 5, [(3, 3)] * 6,
        False, True, True)


def criterion():
    # 作者仓库 MultipleOutputLoss2 只监督 x[-1]，保留实际代码而非擅自改深监督。
    return MultipleOutputLoss2(DC_and_CE_loss(
        {"batch_dice": True, "smooth": 1e-5, "do_bg": False}, {}), None)


def step(model, opt, loss_fn, x, y):
    model.train()
    model.do_ds = True
    opt.zero_grad(set_to_none=True)
    outputs = model(x)
    if len(outputs) != 5 or any(z.shape != (x.shape[0], 9, *x.shape[2:]) for z in outputs):
        raise RuntimeError("Unexpected official UNet++ outputs")
    loss = loss_fn(outputs, [y[:, None]])
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss")
    loss.backward()
    nn.utils.clip_grad_norm_(model.parameters(), 12, error_if_nonfinite=True)
    opt.step()
    return float(loss.detach())


def device_for(c):
    if c["device"] == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    return torch.device(c["device"])


def config():
    return dict(root_path=env("ROOT_PATH", DATA / "train_npz"),
                volume_path=env("VOLUME_PATH", DATA / "test_vol_h5"),
                list_dir=env("LIST_DIR", DATA / "lists/lists_Synapse"),
                output_dir=env("OUTPUT_DIR", ROOT / "model_pth"),
                img_size=env("IMG_SIZE", 224, int), base_features=env("BASE_FEATURES", 30, int),
                batch_size=env("BATCH_SIZE", 2, int), max_epochs=env("MAX_EPOCHS", 1000, int),
                base_lr=env("BASE_LR", 0.01, float), seed=env("SEED", 2222, int),
                num_workers=env("NUM_WORKERS", 4, int), device=env("DEVICE", "cuda"),
                topn=env("SYNAPSE_TOPK_SIZE", 6, int),
                top_enabled=env("SYNAPSE_TOPK_ENABLED", 1, int),
                threshold=env("SYNAPSE_TOPK_DICE_THRESHOLD", 75, float),
                save_last=env("SAVE_LAST", 1, int), monitor_test=env("MONITOR_TEST", 1, int),
                metric_protocol=env("METRIC_PROTOCOL", "author"),
                save_png=env("SAVE_PNG", 1, int), save_probability=env("SAVE_PROBABILITY", 0, int),
                smoke=env("SMOKE_TEST", 0, int), profile_model=env("PROFILE_MODEL", 1, int))


def validate_config(c):
    if c["img_size"] < 64 or c["img_size"] % 32:
        raise ValueError("IMG_SIZE must be >=64 and divisible by 32 for five downsamplings")
    if min(c["base_features"], c["batch_size"], c["max_epochs"], c["topn"]) < 1 or c["num_workers"] < 0:
        raise ValueError("Invalid positive configuration")
    if not np.isfinite(c["base_lr"]) or c["base_lr"] <= 0 or not 0 <= c["threshold"] <= 100:
        raise ValueError("Invalid LR or Dice threshold")
    for k in ("top_enabled", "save_last", "monitor_test", "save_png", "save_probability", "smoke", "profile_model"):
        if c[k] not in (0, 1):
            raise ValueError(f"{k} must be 0 or 1")
    if c["metric_protocol"] not in ("author", "emcad"):
        raise ValueError("METRIC_PROTOCOL must be author or emcad")
    if c["top_enabled"] and not c["monitor_test"] and not c["smoke"]:
        raise ValueError("Disable Top-N when held-out monitoring is disabled")


def native_mean(values):
    arr = np.asarray(values, dtype=float)
    valid = arr[np.isfinite(arr)]
    return float(valid.mean()) if valid.size else float("nan")


def dice_only(p, g, protocol):
    npred, ngt = int(p.sum()), int(g.sum())
    if protocol == "emcad" and not ngt:
        return float(npred > 0)
    if npred + ngt == 0:
        return 0.0 if protocol == "emcad" else float("nan")
    return 2.0 * int(np.count_nonzero(p & g)) / (npred + ngt)


def surface(p, g):
    # EMCAD 同样采用联合前景包围盒精确计算，限制 EDT 内存而不丢弃远端假阳性。
    from scipy.ndimage import binary_erosion, distance_transform_edt, generate_binary_structure
    roi = []
    for axis in range(3):
        others = tuple(i for i in range(3) if i != axis)
        indices = np.flatnonzero(p.any(axis=others) | g.any(axis=others))
        roi.append(slice(indices[0], indices[-1] + 1))
    p, g = p[tuple(roi)], g[tuple(roi)]
    st = generate_binary_structure(3, 1)
    ps = p ^ binary_erosion(p, structure=st, border_value=0)
    gs = g ^ binary_erosion(g, structure=st, border_value=0)
    a = distance_transform_edt(~gs)[ps]
    b = distance_transform_edt(~ps)[gs]
    d = np.concatenate((a, b))
    # 不知道原始物理 spacing 时，距离只能称为体素网格单位。
    return float(np.percentile(d, 95)), float(d.mean())


def metrics(p, g, protocol, full):
    if not full:
        return {"dice": dice_only(p, g, protocol)}
    cm = author_metrics.ConfusionMatrix(p, g)
    tp, fp, tn, fn = cm.get_matrix()
    pe, pf, ge, gf = cm.get_existence()
    if protocol == "emcad" and (pe or ge):
        d = j = float(not pe and ge)
        hd = assd = 0.0
    else:
        d = author_metrics.dice(confusion_matrix=cm)
        j = author_metrics.jaccard(confusion_matrix=cm)
        if pe or ge or (protocol == "author" and (pf or gf)):
            hd = assd = float("nan")
        else:
            hd, assd = surface(p, g)
    return dict(dice=d, hd95=hd, iou=j, assd=assd,
                precision=author_metrics.precision(confusion_matrix=cm),
                recall=author_metrics.recall(confusion_matrix=cm),
                specificity=author_metrics.specificity(confusion_matrix=cm),
                tp=tp, fp=fp, fn=fn, tn=tn)


def save_case(folder, name, x, g, p, c, probabilities):
    dest = folder / name
    dest.mkdir()
    # NPZ 无损保存原尺寸体数据；缺失 DICOM/NIfTI 空间元数据时不制造毫米坐标。
    np.savez_compressed(dest / "volumes.npz", image=x, label=g, prediction=p)
    if probabilities is not None:
        np.savez_compressed(dest / "probabilities_network_grid.npz", probability=probabilities)
    if not c["save_png"]:
        return
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.colors as colors
    from PIL import Image
    from segmentation_mask_overlay import overlay_masks
    palette = ["red", "darkorange", "yellow", "forestgreen", "blue", "purple", "magenta", "cyan"]
    cmap = {k: colors.CSS4_COLORS[k] for k in sorted(colors.CSS4_COLORS) if k in palette}
    for i, (im, gt, pred) in enumerate(zip(x, g, p)):
        prefix = dest / f"slice_{i:04d}"
        plt.imsave(str(prefix) + "_image.png", im, cmap="gray")
        for tag, lab in (("gt", gt), ("pred", pred)):
            Image.fromarray(lab).save(str(prefix) + "_" + tag + "_labels.png")
            fig = overlay_masks(im, [lab == j for j in range(1, 9)],
                                labels=list(NAMES), colors=cmap.copy(), mask_alpha=0.5)
            try:
                fig.savefig(str(prefix) + "_" + tag + "_overlay.png", bbox_inches="tight", dpi=300)
            finally:
                plt.close(fig)
        Image.fromarray(((pred != gt) * 255).astype(np.uint8)).save(str(prefix) + "_error.png")
        Image.fromarray((((pred != 0) & (pred != gt)) * 255).astype(np.uint8)).save(str(prefix) + "_fp.png")
        Image.fromarray((((gt != 0) & (gt != pred)) * 255).astype(np.uint8)).save(str(prefix) + "_fn.png")


@torch.inference_mode()
def evaluate(model, names, c, device, full=False, folder=None):
    # 保证测试仅前向；无 optimizer、无 backward、无 BatchNorm 更新。
    previous, ds = model.training, model.do_ds
    model.eval()
    model.do_ds = False
    rows = []
    try:
        for name in names:
            with h5py.File(Path(c["volume_path"]) / (name + ".npy.h5"), "r") as f:
                x, g = checked(f["image"][:], f["label"][:], 3)
            p = np.empty_like(g)
            probs = [] if folder is not None and c["save_probability"] else None
            shape = (c["img_size"],) * 2
            start = time.perf_counter()
            for i, im in enumerate(x):
                z = torch.from_numpy(np.ascontiguousarray(resize(im, shape, 3), dtype=np.float32))[None, None].to(device)
                logits = model(z)
                if logits.shape != (1, 9, *shape) or not torch.isfinite(logits).all():
                    raise RuntimeError(f"Invalid logits for {name}/{i}")
                if probs is not None:
                    probs.append(logits.softmax(1)[0].cpu().numpy().astype(np.float16))
                lab = logits.argmax(1)[0].cpu().numpy().astype(np.uint8)
                p[i] = resize(lab, im.shape, 0)
            for k, organ in enumerate(ORGANS, 1):
                rows.append(dict(case=name, class_id=k, organ=organ,
                                 **metrics(p == k, g == k, c["metric_protocol"], full)))
            if full:
                print(f"CASE {name} prediction_seconds={time.perf_counter()-start:.3f}", flush=True)
                for row in rows[-8:]:
                    print("CASE_ORGAN", row, flush=True)
            if folder is not None:
                save_case(folder, name, x, g, p, c, np.stack(probs) if probs is not None else None)
        organ_dice = {o: native_mean([r["dice"] for r in rows if r["organ"] == o]) for o in ORGANS}
        result = dict(mean_dice=native_mean(list(organ_dice.values())), per_organ_dice=organ_dice)
        if full:
            keys = FIELDS[:7]
            result["per_organ"] = {o: {k: native_mean([r[k] for r in rows if r["organ"] == o]) for k in keys} for o in ORGANS}
            result["per_case"] = {n: {k: native_mean([r[k] for r in rows if r["case"] == n]) for k in keys} for n in names}
            result["overall"] = {k: native_mean([result["per_organ"][o][k] for o in ORGANS]) for k in keys}
            result["mean_hd95"] = result["overall"]["hd95"]
            result["defined_counts"] = {k: sum(np.isfinite(r[k]) for r in rows) for k in keys}
            result["distance_unit"] = "voxel_grid"
            print("ORGAN_MEANS", result["per_organ"], flush=True)
            print("CASE_MEANS", result["per_case"], flush=True)
            print("OVERALL", result["overall"], "DEFINED_COUNTS", result["defined_counts"], flush=True)
            if folder is not None:
                with (folder / "per_sample.csv").open("w", newline="") as f:
                    writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
                dump(folder / "summary.json", result)
        return result
    finally:
        model.do_ds = ds
        model.train(previous)


@torch.inference_mode()
def profile_model(model, c, device, folder):
    """独立统计单张网络前向；THOP 原始计数不乘2，与端到端耗时区分。"""
    previous, ds = model.training, model.do_ds
    model.eval()
    model.do_ds = False
    x = torch.zeros(1, 1, c["img_size"], c["img_size"], device=device)
    stats = dict(input_shape=list(x.shape), dtype=str(x.dtype), device=str(device),
                 total_parameters=sum(p.numel() for p in model.parameters()),
                 trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    stats["frozen_parameters"] = stats["total_parameters"] - stats["trainable_parameters"]
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)
    try:
        if c.get("profile_model", 1):
            try:
                from thop import profile
                macs, params = profile(model, inputs=(x,), verbose=False)
                stats.update(thop_macs=float(macs), thop_params=float(params),
                             thop_note="THOP raw counts; unsupported operations may be omitted")
            except Exception as exc:
                raise RuntimeError("THOP profiling failed; investigate or explicitly set PROFILE_MODEL=0") from exc
            for _ in range(5):
                model(x)
            sync()
            start = time.perf_counter()
            for _ in range(20):
                model(x)
            sync()
            seconds = (time.perf_counter() - start) / 20
            stats.update(forward_seconds=seconds, forward_fps=1/seconds, warmup=5, repeats=20)
        dump(folder / "complexity.json", stats)
        print("COMPLEXITY", stats, flush=True)
    finally:
        model.do_ds = ds
        model.train(previous)


def checkpoint_name(epoch, result, prefix="epoch"):
    def percent(x):
        return f"{100*x:.2f}"
    organ = "_".join(o + percent(result["per_organ_dice"][o]) for o in ORGANS)
    return f"{prefix}_{epoch:03d}_dice_{percent(result['mean_dice'])}_hd95_{result['mean_hd95']:.2f}_{organ}.pth"


def save_checkpoint(path, model, opt, c, epoch, results):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=opt.state_dict(), config=c,
                    epoch=epoch, metrics=results), tmp)
    tmp.replace(path)
    print("CHECKPOINT", path, flush=True)


def run_train(c):
    validate_config(c)
    train, test = manifests(c)
    c["train_manifest_sha256"] = digest(Path(c["list_dir"]) / "train.txt")
    c["test_manifest_sha256"] = digest(Path(c["list_dir"]) / "test_vol.txt")
    c["git_commit"] = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    c["torch"] = torch.__version__
    c["cuda_runtime"] = torch.version.cuda
    c["cuda_visible_devices"] = os.getenv("CUDA_VISIBLE_DEVICES")
    c["training_log"] = os.getenv("RUN_LOG")
    c["python_executable"] = __import__("sys").executable
    c["conda_prefix"] = os.getenv("CONDA_PREFIX")
    c["train_samples"] = len(train)
    c["test_cases"] = test
    c["protocol"] = "fixed_18_train_12_test"
    random.seed(c["seed"]); np.random.seed(c["seed"]); torch.manual_seed(c["seed"])
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = device_for(c)
    stamp = time.strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid())
    run = Path(c["output_dir"]) / ("SMOKE" if c["smoke"] else "Synapse") / (
        f"UNetPP_img{c['img_size']}_bs{c['batch_size']}_lr{c['base_lr']}_ep{c['max_epochs']}_seed{c['seed']}") / stamp
    run.mkdir(parents=True, exist_ok=False)
    dump(run / "config.json", c)
    print("RUN_DIR", run, "\nCONFIG", c, flush=True)
    if c["monitor_test"]:
        print("WARNING: test-informed checkpoint ranking is exploratory, NOT unbiased held-out evaluation.", flush=True)
    model = make_model(c).to(device)
    print("MODEL", model, "\nPARAMETERS", sum(p.numel() for p in model.parameters()),
          "TRAINABLE", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    print("PRETRAINED: none; official generic network He initialization", flush=True)
    profile_model(model, c, device, run)
    opt = torch.optim.SGD(model.parameters(), lr=c["base_lr"], momentum=0.99, nesterov=True, weight_decay=3e-5)
    loss_fn = criterion()
    loader = DataLoader(Slices(train, c), batch_size=c["batch_size"], shuffle=True,
                        num_workers=c["num_workers"], pin_memory=device.type == "cuda",
                        generator=torch.Generator().manual_seed(c["seed"]))
    board = []
    best = -float("inf")
    history = run / "epochs.csv"
    for epoch in range(1, (1 if c["smoke"] else c["max_epochs"]) + 1):
        begin = time.perf_counter()
        lr = c["base_lr"] * (1 - (epoch - 1) / c["max_epochs"]) ** 0.9
        for group in opt.param_groups:
            group["lr"] = lr
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        total, count = 0.0, 0
        for x, y in loader:
            total += step(model, opt, loss_fn, x.to(device), y.to(device)) * len(x)
            count += len(x)
            if c["smoke"]:
                break
        if count == 0:
            raise RuntimeError("Empty training epoch")
        score, result = float("nan"), None
        if c["smoke"]:
            # 冒烟权重独立；先做严格加载及同输入预测比较，不参与 Top-N。
            path = run / "smoke.pth"
            save_checkpoint(path, model, opt, c, epoch, None)
            model.eval(); model.do_ds = False
            clone = make_model(c).to(device)
            clone.load_state_dict(torch.load(path, map_location="cpu", weights_only=False)["model"], strict=True)
            clone.eval(); clone.do_ds = False
            with torch.inference_mode():
                example = x[:1].to(device)
                torch.testing.assert_close(model(example), clone(example))
            del clone
            print("SMOKE CHECKPOINT_RELOAD PASS", flush=True)
            evaluate(model, test[:1], c, device, full=False)
        elif c["monitor_test"]:
            score = evaluate(model, test, c, device)["mean_dice"]
            enters = np.isfinite(score) and 100 * score >= c["threshold"] and (
                len(board) < c["topn"] or score > min(x[0] for x in board))
            new_best = np.isfinite(score) and score > best and 100 * score >= c["threshold"]
            if (c["top_enabled"] and enters) or (not c["top_enabled"] and new_best) or (epoch == c["max_epochs"] and c["save_last"]):
                result = evaluate(model, test, c, device, full=True)
            if c["top_enabled"] and enters:
                path = run / checkpoint_name(epoch, result)
                save_checkpoint(path, model, opt, c, epoch, result)
                board.append((score, epoch, path.name))
                board.sort(key=lambda z: (-z[0], z[1]))
                for _, _, name in board[c["topn"]:]:
                    (run / name).unlink()
                board = board[:c["topn"]]
                dump(run / "topn.json", board)
            elif not c["top_enabled"] and new_best:
                save_checkpoint(run / "best.pth", model, opt, c, epoch, result)
                best = score
        if not c["smoke"] and epoch == c["max_epochs"] and c["save_last"]:
            name = checkpoint_name(epoch, result, "last_epoch") if result is not None else "last.pth"
            save_checkpoint(run / name, model, opt, c, epoch, result)
        row = dict(epoch=epoch, loss=total/count, lr=lr, test_dice=score,
                   seconds=time.perf_counter()-begin,
                   peak_cuda_bytes=torch.cuda.max_memory_allocated(device) if device.type=="cuda" else 0)
        print("EPOCH", row, flush=True)
        with history.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row))
            if epoch == 1:
                w.writeheader()
            w.writerow(row)


def run_test(args):
    path = Path(args.checkpoint).resolve(strict=True)
    # 只加载信任的本项目 checkpoint；完整 checkpoint 含训练配置。
    ck = torch.load(path, map_location="cpu", weights_only=False)
    c = dict(ck["config"])
    # 测试仅允许显式覆盖数据位置、设备及输出开关；模型结构和输入尺寸沿用训练配置。
    for key, var in (("root_path", "ROOT_PATH"), ("volume_path", "VOLUME_PATH"), ("list_dir", "LIST_DIR"), ("device", "DEVICE")):
        if var in os.environ:
            c[key] = os.environ[var]
    for key, var in (("save_png", "SAVE_PNG"), ("save_probability", "SAVE_PROBABILITY"), ("profile_model", "PROFILE_MODEL")):
        if var in os.environ:
            c[key] = int(os.environ[var])
    validate_config(c)
    _, test = manifests(c, check_train=False)
    if digest(Path(c["list_dir"]) / "test_vol.txt") != c["test_manifest_sha256"]:
        raise ValueError("Test manifest differs from checkpoint")
    device = device_for(c)
    model = make_model(c).to(device)
    model.load_state_dict(ck["model"], strict=True)
    print("STRICT_LOAD PASS", path, "epoch", ck["epoch"], flush=True)
    folder = path.parent / (("SMOKE_test_" if c["smoke"] else "test_") + time.strftime("%Y%m%d_%H%M%S") + "_" + str(os.getpid()))
    folder.mkdir()
    dump(folder / "config.json", c)
    print("TEST_OUTPUT", folder, flush=True)
    profile_model(model, c, device, folder)
    evaluate(model, test[:1] if c["smoke"] else test, c, device, full=True, folder=folder)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["train", "test", "synthetic"])
    parser.add_argument("--checkpoint")
    args = parser.parse_args()
    c = config()
    if args.mode == "train":
        run_train(c)
    elif args.mode == "test":
        if not args.checkpoint:
            parser.error("--checkpoint required")
        run_test(args)
    else:
        validate_config(c)
        device = device_for(c)
        model = make_model(c).to(device)
        opt = torch.optim.SGD(model.parameters(), lr=c["base_lr"], momentum=0.99, nesterov=True)
        x = torch.randn(c["batch_size"], 1, c["img_size"], c["img_size"], device=device)
        y = torch.randint(0, 9, (len(x), c["img_size"], c["img_size"]), device=device)
        before = next(model.parameters()).detach().clone()
        loss = step(model, opt, criterion(), x, y)
        if torch.equal(before, next(model.parameters())):
            raise RuntimeError("First parameter did not update")
        print("SYNTHETIC_FORWARD_BACKWARD_UPDATE PASS", loss, flush=True)


if __name__ == "__main__":
    main()
