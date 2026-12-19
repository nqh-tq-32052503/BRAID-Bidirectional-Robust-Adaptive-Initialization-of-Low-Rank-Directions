import argparse
from collections import OrderedDict
from copy import deepcopy
import json
import os
import random
from time import time as ttime
from typing import Any, Literal
import warnings


def load_env_file(env_path: str = ".env") -> None:
    """Load key=value pairs from a .env file into os.environ if not already set."""
    if not os.path.exists(env_path):
        return
    with open(env_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, val = line.split("=", 1)
            key = key.strip()
            val = val.split("#", 1)[0].strip().strip("'").strip('"')
            if key and key not in os.environ:
                os.environ[key] = val


load_env_file(".env")

# Polyfill huggingface_hub for timm 0.9.8 compatibility (huggingface_hub >= 1.0/2.0 removed repo_type_and_id_from_hf_id)
try:
    import huggingface_hub
    if not hasattr(huggingface_hub, "repo_type_and_id_from_hf_id"):
        def repo_type_and_id_from_hf_id(hf_id: str, hub_url=None):
            return None, None, hf_id
        huggingface_hub.repo_type_and_id_from_hf_id = repo_type_and_id_from_hf_id
except ImportError:
    pass

hf_token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
if hf_token:
    os.environ["HF_TOKEN"] = hf_token
    os.environ["HUGGING_FACE_HUB_TOKEN"] = hf_token
    try:
        import huggingface_hub
        huggingface_hub.login(token=hf_token, add_to_git_credential=False)
    except Exception:
        pass

if os.environ.get("CUDA_VISIBLE_DEVICES"):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(os.environ["CUDA_VISIBLE_DEVICES"]).strip()

os.environ["TIMM_FUSED_ATTN"] = os.environ.get("TIMM_FUSED_ATTN", "0")
warnings.filterwarnings("ignore")

import numpy as np
import torch
from torch import Tensor, nn
from torch.cuda.amp.grad_scaler import GradScaler
from torch.utils.data import DataLoader
import torchvision
import timm
from functools import partial
try:
    import timm.models._hub as timm_hub
    import huggingface_hub
    if not timm_hub._has_hf_hub:
        timm_hub._has_hf_hub = True
        if timm_hub.hf_hub_download is None:
            timm_hub.hf_hub_download = partial(huggingface_hub.hf_hub_download, library_name="timm", library_version=timm.__version__)
except Exception:
    pass
from timm.optim import create_optimizer_v2
from timm.scheduler import create_scheduler_v2
import tqdm
import wandb

from lora.utils import apply_lora, update_braid_subspace
import utils.vit_builder
from utils.vit_builder import VisionTransformer
from utils.dataset_builder import (
    ImagePathDataset,
    ImagePathDatasetClassManager,
    Mixup,
    define_dataset,
)
from utils.continual_manager import ClassIncrementalManager
from utils import misc

torch.set_float32_matmul_precision("high")


DEFAULT_DATA_ROOTS = {
    "imagenet_r": "./data/imagenet-r",
    "cifar100": "./data/CIFAR100",
    "sdomainet": "./data/SDomainNet",
}

ALL_BENCHMARK_CONFIGS = [
    ("imagenet_r", 5),
    ("imagenet_r", 10),
    ("imagenet_r", 20),
    ("cifar100", 10),
    ("sdomainet", 5),
]


def normalize_dataset_name(dataset: str) -> str:
    d = dataset.lower().replace("-", "_")
    if d in ("imagenet_r", "imagenetr"):
        return "imagenet_r"
    if d in ("cifar100", "cifar_100"):
        return "cifar100"
    if d in ("sdomainet", "sdomainnet", "sdomain", "domain", "domainnet"):
        return "sdomainet"
    return dataset


def get_data_root(dataset: str, custom_root: str = None) -> str:
    if custom_root:
        sub_name_map = {
            "imagenet_r": ["imagenet-r", "imagenet_r", "ImageNet-R"],
            "cifar100": ["CIFAR100", "cifar100"],
            "sdomainet": ["SDomainNet", "sdomainet", "domain", "DomainNet"],
        }
        for sub in sub_name_map.get(dataset, [dataset]):
            cand = os.path.join(custom_root, sub)
            if os.path.exists(cand):
                return cand
        return custom_root
    return DEFAULT_DATA_ROOTS.get(dataset, f"./data/{dataset}")


def parse_int_list(input_val) -> list[int]:
    """Parse integers from a single int/str or a comma/space-separated string."""
    if isinstance(input_val, list):
        items = []
        for v in input_val:
            if isinstance(v, str):
                items.extend([int(x.strip()) for x in v.replace(" ", ",").split(",") if x.strip()])
            else:
                items.append(int(v))
        return items
    elif isinstance(input_val, str):
        return [int(x.strip()) for x in input_val.replace(" ", ",").split(",") if x.strip()]
    elif isinstance(input_val, int):
        return [input_val]
    return [int(input_val)]


def parse_float_list(input_val) -> list[float]:
    """Parse floats from a single float/int/str or a comma/space-separated string."""
    if isinstance(input_val, list):
        items = []
        for v in input_val:
            if isinstance(v, str):
                items.extend([float(x.strip()) for x in v.replace(" ", ",").split(",") if x.strip()])
            else:
                items.append(float(v))
        return items
    elif isinstance(input_val, str):
        return [float(x.strip()) for x in input_val.replace(" ", ",").split(",") if x.strip()]
    elif isinstance(input_val, (int, float)):
        return [float(input_val)]
    return [float(input_val)]


def parse_str_list(input_val: str) -> list[str]:
    if not input_val:
        return []
    return [x.strip() for x in input_val.replace(" ", ",").split(",") if x.strip()]


def get_env_config() -> argparse.Namespace:
    """Load all training, model, and BRAID algorithm hyperparameters from environment (.env)."""
    cfg = argparse.Namespace()

    # 1. Benchmark & Experiment Selection
    cfg.all = misc.str2bool(os.environ.get("RUN_ALL_BENCHMARKS", "false"))
    cfg.dataset = normalize_dataset_name(os.environ.get("DATASET", "imagenet_r"))
    data_root_env = os.environ.get("DATA_ROOT", "").strip()
    cfg.data_root = data_root_env if data_root_env else None
    cfg.num_tasks = parse_int_list(os.environ.get("NUM_TASKS", "5"))
    cfg.seed = parse_int_list(os.environ.get("SEEDS", "0"))
    cfg.shuffle_classes = misc.str2bool(os.environ.get("SHUFFLE_CLASSES", "true"))
    cfg.output_dir = os.environ.get("OUTPUT_DIR", "./results").strip()
    cfg.wandb_mode = os.environ.get("WANDB_MODE", "offline").strip()

    # 2. Backbone & Continual Classification Head
    cfg.model = os.environ.get(
        "MODEL_NAME", "vit_base_patch16_224.augreg_in1k"
    ).strip()
    cfg.head_dim_type = os.environ.get("HEAD_DIM_TYPE", "task_classes").strip()
    cfg.logit_type = os.environ.get("LOGIT_TYPE", "head_out").strip()
    cfg.logit_scale = float(os.environ.get("LOGIT_SCALE", "4.605170249938965"))
    cfg.logit_scale_trainable = misc.str2bool(os.environ.get("LOGIT_SCALE_TRAINABLE", "false"))
    cfg.seperate_head = misc.str2bool(os.environ.get("SEPARATE_HEAD", "true"))
    cfg.refine_head = misc.str2bool(os.environ.get("REFINE_HEAD", "false"))
    cfg.consecutive_training = misc.str2bool(os.environ.get("CONSECUTIVE_TRAINING", "true"))
    cfg.training_string = parse_str_list(os.environ.get("TRAINING_TARGETS", "lora,head"))

    # 3. Training & Optimization Hyperparameters
    cfg.epochs = int(os.environ.get("EPOCHS", "10"))
    cfg.batch_size = int(os.environ.get("BATCH_SIZE", "256"))
    cfg.eval_batch_size = int(os.environ.get("EVAL_BATCH_SIZE", "100"))
    cfg.lr = float(os.environ.get("LR", "1e-3"))
    cfg.head_lr = float(os.environ.get("HEAD_LR", "1e-2"))
    cfg.lr_scale = float(os.environ.get("LR_SCALE", "10.0"))
    cfg.lr_scale_patterns = None
    cfg.optimizer = os.environ.get("OPTIMIZER", "adamW").strip()
    cfg.weight_decay = float(os.environ.get("WEIGHT_DECAY", "5e-5"))
    cfg.lr_sch = os.environ.get("LR_SCHEDULER", "multistep").strip()
    cfg.warmup_epochs = int(os.environ.get("WARMUP_EPOCHS", "0"))
    cfg.min_lr = float(os.environ.get("MIN_LR", "1e-5"))
    cfg.decay_milestones = parse_int_list(os.environ.get("DECAY_MILESTONES", "5,8"))
    cfg.decay_epochs = int(os.environ.get("DECAY_EPOCHS", "1000"))
    cfg.decay_rate = float(os.environ.get("DECAY_RATE", "0.1"))
    cfg.temperature = float(os.environ.get("TEMPERATURE", "30.0"))

    # 4. Data Augmentation & DataLoader Settings
    cfg.transform_type = os.environ.get("TRANSFORM_TYPE", "autoaug").strip()
    cfg.expand_times = int(os.environ.get("EXPAND_TIMES", "10"))
    cfg.prob_cutmixup = float(os.environ.get("PROB_CUTMIXUP", "0.0"))
    cfg.use_amp = misc.str2bool(os.environ.get("USE_AMP", "false"))
    cfg.sample_type = os.environ.get("SAMPLE_TYPE", "image").strip()
    cfg.workers = int(os.environ.get("NUM_WORKERS", "16"))
    cfg.eval_workers = int(os.environ.get("EVAL_WORKERS", "4"))
    cfg.timeout = int(os.environ.get("DATALOADER_TIMEOUT", "30"))
    cfg.persistent_workers = misc.str2bool(os.environ.get("PERSISTENT_WORKERS", "false"))
    cfg.show_bar = misc.str2bool(os.environ.get("SHOW_BAR", "true"))

    # 5. BRAID & LoRA Method Hyperparameters
    cfg.rank = int(os.environ.get("LORA_RANK", "10"))
    cfg.alpha = float(os.environ.get("LORA_ALPHA", "20.0"))
    cfg.lora_targets = parse_str_list(os.environ.get("LORA_TARGETS", "k,v"))
    cfg.braid_optim_steps = int(os.environ.get("BRAID_OPTIM_STEPS", "1"))
    cfg.braid_tau_scaling = float(os.environ.get("BRAID_TAU_SCALING", "0.5"))
    cfg.braid_dual_lr_ratio = float(os.environ.get("BRAID_DUAL_LR_RATIO", "0.5"))
    cfg.braid_hedge_scale = parse_float_list(os.environ.get("BRAID_HEDGE_SCALE", "1.0"))
    cfg.braid_matrix_sqrt_eps = float(os.environ.get("BRAID_MATRIX_SQRT_EPS", "1e-12"))

    return cfg


class GlobalVarsManager:
    args: argparse.Namespace
    path_data_dict: dict[str, ImagePathDataset]
    cl_mngr: ClassIncrementalManager
    acc_mat_dict: OrderedDict[str, np.ndarray]
    cache_dict: dict
    param_dict: dict[Literal["base_params", "task_params_"], OrderedDict[str, Tensor]]
    label_map_g2l: dict[int, tuple[int, int, int]]

    def init_from_args(self, args: argparse.Namespace):
        self.args = args
        _dataset_class_manager = ImagePathDatasetClassManager(**{args.dataset: args.data_root})
        self.path_data_dict = {
            "train": _dataset_class_manager[args.dataset](train=True),
            "eval": _dataset_class_manager[args.dataset](train=False),
        }
        self.cl_mngr = ClassIncrementalManager(
            self.path_data_dict["eval"].class_list,
            args.num_tasks,
            args.seed,
            shuffle=args.shuffle_classes,
        )
        self.acc_mat_dict = OrderedDict(
            AccClassIncMat=np.zeros([_nt := self.cl_mngr.num_tasks, _nt]),
            AccClassIncList=np.zeros([_nt]),
        )
        self.cache_dict = {
            "epoch_losses": {},
            "eval_records": [],
            "eval_summaries": [],
            "task_classes": {},
        }
        self.param_dict = {}
        self.label_map_g2l = {}

    def update_label_maps(self, taskid: int, task_classes: list[int]) -> dict[int, tuple[int, int, int]]:
        _g2l_map = misc.make_label_maps(taskid, task_classes)
        if not all([_k not in self.label_map_g2l.keys() for _k in _g2l_map.keys()]):
            print("The global_to_local label map has been fully loaded, which is not expected.")
        self.label_map_g2l.update(_g2l_map)
        return _g2l_map


def seed_etc_options(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    np.set_printoptions(precision=4, linewidth=256)
    torch.set_printoptions(linewidth=256)
    torchvision.set_image_backend("accimage")


def set_model_mode(
    GVM: GlobalVarsManager,
    model: VisionTransformer,
    training: bool,
    to_gpu: bool = True,
    training_string: tuple[str] = ("lora", "head"),
    taskid: int = 0,
) -> VisionTransformer:
    for name, p in model.named_parameters():
        p.requires_grad_(False)
        if training:
            if "head" in name:
                p.requires_grad_(True)
            if "lora_B" in name:
                param_task_id = name.split("lora_B.")[1]
                if str(taskid) in param_task_id:
                    p.requires_grad_(True)

    model.eval()
    for n, m in model.named_modules():
        if training and any([(_s in n) and not isinstance(m, nn.Identity) for _s in training_string]):
            m.train()
        else:
            m.eval()

    if to_gpu:
        model.cuda()

    return model


def set_learning_rates(
    GVM: GlobalVarsManager,
    model: VisionTransformer,
    base_lr: float,
    head_lr: float,
) -> list[dict[str, Tensor | float]]:
    param_lr_groups = [
        {"params": [], "lr": base_lr},
        {"params": [], "lr": head_lr},
    ]
    lr_param_dict = {_p["lr"]: [] for _p in param_lr_groups}

    for name, p in model.named_parameters():
        if p.requires_grad:
            _group_idx = 1 if "head" in name else 0
            param_lr_groups[_group_idx]["params"].append(p)
            lr_param_dict[param_lr_groups[_group_idx]["lr"]].append(name)
    return param_lr_groups


def train_one_epoch(
    GVM: GlobalVarsManager,
    curr_epoch: int,
    dataloader: DataLoader,
    model: VisionTransformer,
    criterion: nn.CrossEntropyLoss,
    optimizer: torch.optim.Optimizer,
    taskid: int,
    last_epoch: bool = False,
) -> tuple[str, OrderedDict[str, float]]:
    args = GVM.args
    temperature: float = args.temperature
    use_amp: bool = args.use_amp
    assert temperature > 0.0

    _use_cutmixup = args.prob_cutmixup > 0

    if _use_cutmixup:
        cutmixup_fn = Mixup(
            mixup_alpha=1.0,
            cutmix_alpha=1.0,
            prob=args.prob_cutmixup,
            switch_prob=0.5,
            mode="batch",
            num_classes=len(GVM.cl_mngr.current_task_classes),
        )

    amp_scalar = GradScaler(enabled=use_amp)
    scalar_meter = misc.ScalarMeter(
        loss="samp_avg:.4f", batch_time="step_sum:.3f"
    )
    _btimer = ttime()

    pbar = tqdm.tqdm(
        enumerate(dataloader, 1),
        total=len(dataloader),
        dynamic_ncols=True,
        disable=not GVM.args.show_bar,
    )
    for i_batch, (images, target) in pbar:
        images: Tensor = images.cuda(non_blocking=True)
        target: Tensor = target.cuda(non_blocking=True)

        if _use_cutmixup:
            mix_img, mix_lbl = cutmixup_fn(images, target)
        else:
            mix_img = images
            mix_lbl = target

        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            logits: Tensor = model(mix_img, get_cur_feat=last_epoch)

        if i_batch == 1:
            if args.seperate_head:
                assert logits.shape[1] == len(GVM.cl_mngr.current_task_classes)
            else:
                assert logits.shape[1] == len(GVM.cl_mngr.sofar_task_classes)

        ce_loss = criterion(logits / temperature, mix_lbl)
        loss: Tensor = ce_loss

        optimizer.zero_grad()
        amp_scalar.scale(loss).backward()

        amp_scalar.unscale_(optimizer)
        amp_scalar.step(optimizer)
        amp_scalar.update()

        batch_time = ttime() - _btimer
        pbar.set_postfix(loss=f"{loss.item():.4f}")
        scalar_meter.add_step_value(
            len(images), loss=loss.item(), batch_time=batch_time
        )
        _btimer = ttime()

        wandb.log({f"train_loss/loss_{taskid}": loss.item()})

    _epoch_avg_dict = scalar_meter.update_epoch_average_value()
    _epoch_scalar_str = scalar_meter.format_outout(_epoch_avg_dict)
    return _epoch_scalar_str, _epoch_avg_dict


def cache_state(GVM: GlobalVarsManager, taskid: int, model: VisionTransformer):
    if taskid == 0:
        base_params = OrderedDict()
    task_params = OrderedDict()

    for n, p in model.named_parameters():
        if p.requires_grad:
            task_params[n] = p.clone()
            wandb.log({"train_acc/task_params": torch.norm(p).item()})
        else:
            if taskid == 0:
                base_params[n] = p.clone()

    if taskid == 0:
        GVM.param_dict["base_params"] = base_params
    GVM.param_dict[f"task_params_{taskid}"] = task_params


def train_one_task(
    GVM: GlobalVarsManager,
    taskid: int,
    task_classes: list[int],
    model: VisionTransformer,
    args: argparse.Namespace,
    **kwargs,
) -> VisionTransformer:
    args = GVM.args

    _ttimer = ttime()
    _ntstr = str(GVM.cl_mngr.num_tasks)

    model: VisionTransformer = set_model_mode(
        GVM,
        model,
        training=True,
        training_string=GVM.cache_dict["training_string"],
        taskid=taskid,
    )
    model = modify_head(GVM, model, training=True, task_classes=task_classes)

    dataset = define_dataset(
        GVM,
        task_classes,
        training=True,
        transform_type=args.transform_type,
        target_map_to_local=args.seperate_head,
        expand_times=args.expand_times,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
        timeout=args.timeout if args.workers > 0 else 0,
        drop_last=args.prob_cutmixup > 0,
        persistent_workers=args.persistent_workers,
    )

    criterion = nn.CrossEntropyLoss().cuda()

    if args.lr_scale == 1:
        param_groups = filter(lambda p: p.requires_grad, model.parameters())
    else:
        param_groups = set_learning_rates(GVM, model, args.lr, args.head_lr)

    GVM.cache_dict["update_proj_dict"] = {}
    optimizer = create_optimizer_v2(
        param_groups,
        opt=args.optimizer if args.optimizer else "adamW",
        lr=args.lr,
        weight_decay=args.weight_decay,
        foreach=True,
    )

    scheduler, num_epochs = create_scheduler_v2(
        optimizer,
        sched=args.lr_sch,
        num_epochs=args.epochs,
        decay_epochs=args.decay_epochs,
        decay_milestones=args.decay_milestones,
        decay_rate=args.decay_rate,
        min_lr=args.min_lr,
        warmup_epochs=args.warmup_epochs,
        warmup_lr=args.min_lr,
    )
    assert num_epochs == args.epochs

    all_param = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(
        f"Trainable params: {trainable_params}, Original params: {all_param}, Trainable ratio: {trainable_params / all_param}"
    )

    update_braid_subspace(taskid, model, "before")
    torch.cuda.empty_cache()

    GVM.cache_dict["epoch_losses"][taskid + 1] = []
    GVM.cache_dict["task_classes"][taskid + 1] = [int(c) for c in task_classes]

    for epoch in range(1, args.epochs + 1):
        get_cur_feat = epoch == args.epochs
        _epoch_scalar_str, _epoch_avg_dict = train_one_epoch(
            GVM,
            epoch,
            dataloader,
            model,
            criterion,
            optimizer,
            taskid,
            last_epoch=get_cur_feat,
        )
        print(
            f"Task [{taskid+1:>{len(_ntstr)}}/{_ntstr}] Epoch [{epoch:>{len(_nestr:=str(args.epochs))}}/{_nestr}]:: {_epoch_scalar_str}"
        )
        GVM.cache_dict["epoch_losses"][taskid + 1].append(
            {
                "epoch": epoch,
                "loss": round(float(_epoch_avg_dict["loss"]), 4),
                "batch_time": round(float(_epoch_avg_dict["batch_time"]), 3),
            }
        )
        scheduler.step(epoch)

    cache_state(GVM, taskid, model)
    update_braid_subspace(taskid, model, "after")

    model.remove_text_features()
    print(
        f"Task [{taskid+1:>{len(_ntstr)}}/{_ntstr}]:: Training time = {misc.format_duration(ttime() - _ttimer)}"
    )

    return model


def evaluate_one_task(
    GVM: GlobalVarsManager,
    train_taskid: int,
    eval_taskid: int,
    eval_task_classes: list[int],
    model: VisionTransformer,
) -> OrderedDict[str, float]:
    use_amp: bool = GVM.args.use_amp
    _ttimer = ttime()

    dataset = define_dataset(
        GVM,
        eval_task_classes,
        training=False,
        transform_type=GVM.args.transform_type,
        target_map_to_local=False,
    )
    dataloader = DataLoader(
        dataset,
        batch_size=GVM.args.eval_batch_size,
        shuffle=False,
        num_workers=GVM.args.eval_workers,
        pin_memory=True,
        timeout=GVM.args.timeout if GVM.args.eval_workers > 0 else 0,
    )

    set_model_mode(GVM, model, training=False)
    scalar_meter = misc.ScalarMeter(acc_class_inc="samp_avg:>6.2%")

    torch.cuda.empty_cache()
    for images, target in tqdm.tqdm(
        dataloader,
        total=len(dataloader),
        dynamic_ncols=True,
        disable=not GVM.args.show_bar,
    ):
        images: Tensor = images.cuda(non_blocking=True)
        target: Tensor = target.cuda(non_blocking=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            with torch.no_grad():
                logits: Tensor = model(images)

        assert logits.ndim == 2
        assert logits.shape[1] == len(
            GVM.cl_mngr.sofar_task_classes
        ), f"{logits.shape}, {len(GVM.cl_mngr.sofar_task_classes)}"

        _preds = logits.argmax(dim=1)

        acc_class_inc, _, _ = misc.calc_acc_topnn_dynamically(_preds, target)
        scalar_meter.add_step_value(target.shape[0], acc_class_inc=acc_class_inc)

    assert len(dataset) == len(scalar_meter)
    result_dict = scalar_meter.update_epoch_average_value()
    eval_duration = ttime() - _ttimer
    print(
        f"Task [{train_taskid+1}/{GVM.cl_mngr.num_tasks}]:: Eval [{eval_taskid+1:>{len(_tt:=str(train_taskid+1))}}/{_tt}]: eval_time={eval_duration:.1f}s, {scalar_meter.format_outout(result_dict)}"
    )
    wandb.log({f"acc/{eval_taskid}": result_dict["acc_class_inc"]})
    result_dict["num_samples"] = len(dataset)

    GVM.cache_dict["eval_records"].append(
        {
            "current_task_id": train_taskid + 1,
            "eval_task_id": eval_taskid + 1,
            "eval_time_sec": round(float(eval_duration), 2),
            "acc_class_inc": round(float(result_dict["acc_class_inc"]) * 100, 2),
        }
    )

    return result_dict


def evaluate_tasks_sofar(GVM: GlobalVarsManager, train_taskid: int, model: VisionTransformer):
    model = modify_head(GVM, model, training=False)
    torch.cuda.empty_cache()
    average_acc_meter = misc.ScalarMeter(acc_class_inc="samp_avg:>6.2%")

    pbar = tqdm.tqdm(
        range(GVM.cl_mngr.current_taskid + 1),
        total=GVM.cl_mngr.current_taskid + 1,
        dynamic_ncols=True,
        disable=not GVM.args.show_bar,
        desc="Evaluating sofar tasks...",
    )
    for eval_taskid in pbar:
        eval_task_classes = GVM.cl_mngr.get_classes(eval_taskid)
        one_result_dict = evaluate_one_task(
            GVM, train_taskid, eval_taskid, eval_task_classes, model
        )
        pbar.set_postfix(one_result_dict)
        GVM.acc_mat_dict["AccClassIncMat"][train_taskid, eval_taskid] = one_result_dict[
            "acc_class_inc"
        ]
        average_acc_meter.add_step_value(**one_result_dict)
    model.remove_text_features()

    avg_result_dict = average_acc_meter.update_epoch_average_value()
    GVM.acc_mat_dict["AccClassIncList"][train_taskid] = avg_result_dict["acc_class_inc"]


def task_ending_info(GVM: GlobalVarsManager):
    current_taskid = GVM.cl_mngr.current_taskid
    caa = float(np.mean(GVM.acc_mat_dict["AccClassIncList"][: current_taskid + 1]))
    acc_info_dict = {
        "class_inc_last_faa": float(GVM.acc_mat_dict["AccClassIncList"][current_taskid]),
        "class_inc_last_forg": misc.calc_forgetting(
            GVM.acc_mat_dict["AccClassIncMat"], current_taskid
        ),
        "class_inc_last_caa": caa,
    }
    wandb.log(
        {
            "eval/class_inc_last_faa": acc_info_dict["class_inc_last_faa"],
            "eval/class_inc_last_forg": acc_info_dict["class_inc_last_forg"],
            "eval/class_inc_last_caa": acc_info_dict["class_inc_last_caa"],
        }
    )
    _formatter = misc.ScalarFormatter(
        sep=" | ",
        class_inc_last_faa=">6.2%",
        class_inc_last_forg=">6.2%",
        class_inc_last_caa=">6.2%",
    )

    GVM.cache_dict["eval_summaries"].append(
        {
            "task_id": current_taskid + 1,
            "FAA": round(acc_info_dict["class_inc_last_faa"] * 100, 2),
            "CAA": round(acc_info_dict["class_inc_last_caa"] * 100, 2),
            "forgetting": round(acc_info_dict["class_inc_last_forg"] * 100, 2),
        }
    )

    print(f":: ** Results of task [{current_taskid+1}]: [ {_formatter(**acc_info_dict)} ] **")
    print(
        f":: ** Time so far: {misc.format_duration(ttime() - GVM.cache_dict['exp_start_time'])} **"
    )


def get_head_dim_arg_dict(
    GVM: GlobalVarsManager, args: argparse.Namespace, current_task_classes: list[int]
) -> dict[Literal["num_classes"], int]:
    head_dim_arg_dict = {}
    head_dim_type = args.head_dim_type

    match args.logit_type:
        case "sim_imgtext":
            assert head_dim_type in ("pretrained", "text_dim")
        case "head_out":
            assert head_dim_type in ("task_classes",)

    match head_dim_type:
        case "task_classes":
            head_dim_arg_dict["num_classes"] = (
                len(current_task_classes)
                if args.seperate_head
                else len(GVM.cl_mngr.sofar_task_classes)
            )
        case "pretrained":
            pass
        case "text_dim":
            head_dim_arg_dict["num_classes"] = 512
        case _:
            raise ValueError(head_dim_type)
    return head_dim_arg_dict


def modify_head(GVM: GlobalVarsManager, model: VisionTransformer, training: bool, **kwargs):
    args: argparse.Namespace = GVM.args

    if training:
        _target_classes = (
            kwargs["task_classes"] if args.seperate_head else GVM.cl_mngr.sofar_task_classes
        )
    else:
        _target_classes = GVM.cl_mngr.sofar_task_classes

    if model.head.out_features != len(_target_classes):
        _mh = deepcopy(model.head)
        _mdevice = _mh.weight.device
        _mdtype = _mh.weight.dtype
        model.head = _mh.__class__(
            _mh.in_features, len(_target_classes), _mh.bias is not None, _mdevice, _mdtype
        )
        model.head.requires_grad_(_mh.weight.requires_grad)

        if training:
            assert model.head.weight.requires_grad
        else:
            assert _mh.out_features == len(
                GVM.cl_mngr.current_task_classes
            ), f"{_mh.out_features}, {len(GVM.cl_mngr.current_task_classes)}"
            _hw = torch.cat(
                [
                    GVM.param_dict[f"task_params_{_t}"]["head.weight"].data.to(_mdevice, _mdtype)
                    for _t in range(GVM.cl_mngr.current_taskid + 1)
                ]
            )
            assert model.head.weight.data.shape == _hw.shape
            model.head.weight.data = _hw

            if _mh.bias is not None:
                _hb = torch.cat(
                    [
                        GVM.param_dict[f"task_params_{_t}"]["head.bias"].data.to(_mdevice, _mdtype)
                        for _t in range(GVM.cl_mngr.current_taskid + 1)
                    ]
                )
                assert model.head.bias.data.shape == _hb.shape
                model.head.bias.data = _hb

    return model


def save_experiment_results(GVM: GlobalVarsManager) -> str:
    """Save structured JSON evaluation metrics for the current experiment run."""
    args = GVM.args
    runs_dir = os.path.join(args.output_dir, "runs")
    os.makedirs(runs_dir, exist_ok=True)

    num_tasks = GVM.cl_mngr.num_tasks
    acc_mat = GVM.acc_mat_dict["AccClassIncMat"] * 100.0

    accuracy_matrix = {}
    task_retention = {}
    for i in range(num_tasks):
        t_cur = i + 1
        accuracy_matrix[f"after_task_{t_cur}"] = {}
        for j in range(i + 1):
            t_eval = j + 1
            val = round(float(acc_mat[i, j]), 2)
            accuracy_matrix[f"after_task_{t_cur}"][f"task_{t_eval}"] = val
            if t_eval not in task_retention:
                task_retention[t_eval] = {
                    "task_id": t_eval,
                    "initial_acc": val,
                    "final_acc": None,
                    "forgetting": None,
                }
            if i == num_tasks - 1:
                task_retention[t_eval]["final_acc"] = val
                init_acc = task_retention[t_eval]["initial_acc"]
                task_retention[t_eval]["forgetting"] = round(init_acc - val, 2)

    final_summary = GVM.cache_dict["eval_summaries"][-1] if GVM.cache_dict["eval_summaries"] else {}

    run_data = {
        "metadata": {
            "dataset": args.dataset,
            "num_tasks": args.num_tasks,
            "seed": args.seed,
            "model": args.model,
            "rank": args.rank,
            "alpha": args.alpha,
            "lora_targets": args.lora_targets,
            "braid_optim_steps": args.braid_optim_steps,
            "braid_tau_scaling": args.braid_tau_scaling,
            "braid_dual_lr_ratio": args.braid_dual_lr_ratio,
            "braid_hedge_scale": getattr(args, "braid_hedge_scale", 1.0),
            "braid_matrix_sqrt_eps": args.braid_matrix_sqrt_eps,
            "lr": args.lr,
            "head_lr": args.head_lr,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "temperature": args.temperature,
            "total_time_sec": round(ttime() - GVM.cache_dict["exp_start_time"], 2),
        },
        "final_metrics": final_summary,
        "evaluation_results": GVM.cache_dict["eval_summaries"],
        "past_task_accuracy": {
            "accuracy_matrix": accuracy_matrix,
            "task_retention_summary": list(task_retention.values()),
            "records": GVM.cache_dict["eval_records"],
        },
        "epoch_losses": [
            {
                "task_id": t_id,
                "classes": GVM.cache_dict["task_classes"].get(t_id, []),
                "epochs": GVM.cache_dict["epoch_losses"].get(t_id, []),
            }
            for t_id in sorted(GVM.cache_dict["epoch_losses"].keys())
        ],
    }

    scale = getattr(args, "braid_hedge_scale", 1.0)
    scale_suffix = "" if scale == 1.0 else f"_scale{scale}"
    run_filepath = os.path.join(
        runs_dir, f"{args.dataset}_{args.num_tasks}tasks_seed{args.seed}{scale_suffix}.json"
    )
    with open(run_filepath, "w", encoding="utf-8") as f:
        json.dump(run_data, f, indent=2)
    print(f":: ** Saved experiment metrics to {run_filepath} **")

    update_summary_json(args.output_dir)
    return run_filepath


def update_summary_json(output_dir: str):
    """Aggregate all completed run JSON files in output_dir/runs into summary_results.json."""
    runs_dir = os.path.join(output_dir, "runs")
    if not os.path.exists(runs_dir):
        return

    grouped: dict[str, list[dict[str, Any]]] = {}
    for fname in sorted(os.listdir(runs_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(runs_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                data = json.load(f)
            meta = data.get("metadata", {})
            scale = meta.get("braid_hedge_scale", 1.0)
            scale_suffix = "" if scale == 1.0 else f"_scale{scale}"
            key = f"{meta['dataset']}_{meta['num_tasks']}tasks{scale_suffix}"
            grouped.setdefault(key, []).append(data)
        except Exception:
            continue

    summary = {}
    for key, runs in grouped.items():
        dataset = runs[0]["metadata"]["dataset"]
        num_tasks = runs[0]["metadata"]["num_tasks"]
        seeds = sorted([r["metadata"]["seed"] for r in runs])
        per_task_metrics = {}

        for t_idx in range(1, num_tasks + 1):
            faa_vals, caa_vals, forg_vals = [], [], []
            for r in runs:
                for ev in r.get("evaluation_results", []):
                    if ev["task_id"] == t_idx:
                        faa_vals.append(ev["FAA"])
                        caa_vals.append(ev["CAA"])
                        forg_vals.append(ev["forgetting"])
            if faa_vals:
                per_task_metrics[f"task_{t_idx}"] = {
                    "FAA": {
                        "mean": round(float(np.mean(faa_vals)), 2),
                        "max": round(float(np.max(faa_vals)), 2),
                        "std": float(np.std(faa_vals)),
                    },
                    "CAA": {
                        "mean": round(float(np.mean(caa_vals)), 2),
                        "max": round(float(np.max(caa_vals)), 2),
                        "std": float(np.std(caa_vals)),
                    },
                    "forgetting": {
                        "mean": round(float(np.mean(forg_vals)), 2),
                        "max": round(float(np.max(forg_vals)), 2),
                        "std": float(np.std(forg_vals)),
                    },
                    "n_seeds": len(faa_vals),
                }

        summary[key] = {
            "dataset": dataset,
            "num_tasks": num_tasks,
            "seeds_found": seeds,
            "per_task_metrics": per_task_metrics,
        }

    summary_path = os.path.join(output_dir, "summary_results.json")
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)


def run_single_experiment(exp_args: argparse.Namespace):
    """Execute a single continual learning experiment for a given dataset, num_tasks, and seed."""
    seed_etc_options(exp_args.seed)

    GVM = GlobalVarsManager()
    GVM.init_from_args(exp_args)

    GVM.cache_dict["exp_start_time"] = ttime()
    wandb_name = f"{exp_args.seed}" if exp_args.braid_hedge_scale == 1.0 else f"{exp_args.seed}_scale{exp_args.braid_hedge_scale}"
    wandb.init(
        name=wandb_name,
        mode=exp_args.wandb_mode,
        group="braid",
        project=f"{exp_args.dataset}_{exp_args.num_tasks}",
        reinit=True,
    )

    for taskid, current_task_classes in GVM.cl_mngr:
        print(f"{'#'*90} Task: [{taskid+1}/{GVM.cl_mngr.num_tasks}] {'#'*90}")
        print(f"Current classes ({len(current_task_classes)}): {current_task_classes}")

        if not exp_args.consecutive_training or taskid == 0:
            _other_args_dict = misc.get_specific_args_dict(exp_args, "logit_")
            _head_dim_arg_dict = get_head_dim_arg_dict(GVM, exp_args, current_task_classes)

            model: VisionTransformer = timm.create_model(
                exp_args.model,
                pretrained=True,
                pretrained_strict=False,
                **_head_dim_arg_dict,
                other_args_dict=_other_args_dict,
            )
            GVM.cache_dict["pretrained_cfg"] = deepcopy(model.pretrained_cfg)

        model.num_tasks = exp_args.num_tasks
        apply_lora(
            argparse.Namespace(
                encoder="both",
                params=exp_args.lora_targets,
                r=exp_args.rank,
                alpha=exp_args.alpha,
                task_id=taskid,
                num_tasks=exp_args.num_tasks,
                braid_optim_steps=exp_args.braid_optim_steps,
                braid_tau_scaling=exp_args.braid_tau_scaling,
                braid_dual_lr_ratio=exp_args.braid_dual_lr_ratio,
                braid_hedge_scale=exp_args.braid_hedge_scale,
                braid_matrix_sqrt_eps=exp_args.braid_matrix_sqrt_eps,
            ),
            model,
        )
        GVM.update_label_maps(taskid, current_task_classes)
        GVM.cache_dict["training_string"] = exp_args.training_string
        model = train_one_task(GVM, taskid, current_task_classes, model, exp_args)
        evaluate_tasks_sofar(GVM, taskid, model)
        task_ending_info(GVM)

    save_experiment_results(GVM)
    wandb.finish()


def main():
    args = get_env_config()
    seed_list = args.seed
    hedge_scale_list = args.braid_hedge_scale

    if args.all:
        experiments = []
        for dataset, num_tasks in ALL_BENCHMARK_CONFIGS:
            for scale in hedge_scale_list:
                for seed in seed_list:
                    experiments.append((dataset, num_tasks, seed, scale))
        print("Running full BRAID benchmark suite (RUN_ALL_BENCHMARKS=true)")
    else:
        dataset = normalize_dataset_name(args.dataset)
        num_tasks_list = args.num_tasks
        experiments = []
        for num_tasks in num_tasks_list:
            for scale in hedge_scale_list:
                for seed in seed_list:
                    experiments.append((dataset, num_tasks, seed, scale))

    total_exps = len(experiments)
    print(f"Total experiments to run: {total_exps}")
    print(f"  - seeds: {seed_list}")
    print(f"  - hedge_scales: {hedge_scale_list}")
    print(f"  - LoRA rank={args.rank}, alpha={args.alpha}, targets={args.lora_targets}")
    print(
        f"  - BRAID K={args.braid_optim_steps}, tau_scaling={args.braid_tau_scaling}, "
        f"dual_lr_ratio={args.braid_dual_lr_ratio}"
    )
    if args.all:
        print(
            "  - benchmark suite: ImageNet-R (5, 10, 20 tasks), CIFAR-100 (10 tasks), SDomainNet (5 tasks)\n"
        )
    else:
        print(f"  - dataset: {args.dataset}")
        print(f"  - num_tasks: {args.num_tasks}\n")

    for idx, (dataset, num_tasks, seed, scale) in enumerate(experiments, 1):
        exp_args = deepcopy(args)
        exp_args.dataset = dataset
        exp_args.num_tasks = int(num_tasks)
        exp_args.seed = int(seed)
        exp_args.braid_hedge_scale = float(scale)
        exp_args.data_root = get_data_root(dataset, args.data_root)

        print(f"{'='*80}")
        print(
            f"Running Experiment [{idx}/{total_exps}]: dataset={exp_args.dataset}, "
            f"num_tasks={exp_args.num_tasks}, seed={exp_args.seed}, hedge_scale={exp_args.braid_hedge_scale}, data_root={exp_args.data_root}"
        )
        print(f"{'='*80}")

        run_single_experiment(exp_args)


if __name__ == "__main__":
    main()