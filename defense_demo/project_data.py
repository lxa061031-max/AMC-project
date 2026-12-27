"""答辩界面的只读数据与推理接口。训练逻辑保留在父目录的 main.py。"""

import json
import sys
from pathlib import Path

import numpy as np
import streamlit as st
import torch
from scipy.io import loadmat

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from main import (  # noqa: E402
    CLASSES, DEFAULT_SOURCE, REUSED, VARIANTS, build_variant, classification_metrics,
    file_hash, matlab_text,
)

COMPARISON = {"cnn": "CNN", "cnn_lstm": "CNN-LSTM", "resnet": "ResNet", "m111": "Proposed"}
FACTORIAL = DEFAULT_SOURCE.parent / f"factorial_{DEFAULT_SOURCE.name}"
MAT_PATH = Path(__file__).resolve().parent / "data" / "RML2016.10b_paper6.mat"
PLOT_IMAGE = PROJECT / "architecture_diagram/paper_style_v2/proposed_paper_style_zh.png"


def result_folder(name):
    if name in REUSED:
        return DEFAULT_SOURCE / REUSED[name]
    return (FACTORIAL if name in VARIANTS else DEFAULT_SOURCE) / name


@st.cache_data(max_entries=11, ttl=60)
def predictions(name):
    """Return the original evaluation records in saved test-split order."""
    path = result_folder(name) / "test_predictions.npz"
    with np.load(path, allow_pickle=False) as data:
        record = {key: data[key] for key in ("indices", "truth", "prediction", "snr")}
    with np.load(DEFAULT_SOURCE / "split_indices.npz", allow_pickle=False) as split:
        if not np.array_equal(record["indices"], split["test"]):
            raise ValueError(f"{name} 的样本顺序与课题测试划分不一致。")
    return record


@st.cache_data(max_entries=176, ttl=60)
def test_metrics(name, snr=None):
    record = predictions(name)
    mask = np.ones(record["truth"].size, dtype=bool) if snr is None else record["snr"] == snr
    truth, predicted = record["truth"][mask], record["prediction"][mask]
    matrix = np.zeros((len(CLASSES), len(CLASSES)), dtype=int)
    np.add.at(matrix, (truth, predicted), 1)
    return classification_metrics(truth, predicted), matrix


@st.cache_resource(max_entries=1, show_spinner="正在读取课题的原始 I/Q 测试样本…")
def test_waveforms(file_version):
    # 文件版本参数用于缓存失效，避免替换 MAT 后继续使用旧样本。
    protocol = json.loads((DEFAULT_SOURCE / "protocol.json").read_text(encoding="utf-8"))
    if file_hash(MAT_PATH) != protocol["dataset_sha256"]:
        raise ValueError("MAT 文件与实验协议的 SHA-256 不一致。")
    saved = predictions("m111")
    ids = saved["indices"]
    data = loadmat(MAT_PATH, variable_names=["X", "labelNames", "sampleSNR"])
    raw = data["X"]
    if raw.ndim != 4 or raw.shape[:3] != (2, 128, 1) or np.iscomplexobj(raw):
        raise ValueError("MAT 文件中的 X 应为 [2, 128, 1, N] 实数数组。")
    aliases = {"16QAM": "QAM16", "64QAM": "QAM64"}
    labels = [matlab_text(v).strip().upper() for v in data["labelNames"].ravel()[ids]]
    labels = np.array([CLASSES.index(aliases.get(v, v)) for v in labels])
    if not np.array_equal(labels, saved["truth"]) or not np.array_equal(
        data["sampleSNR"].ravel()[ids], saved["snr"],
    ):
        raise ValueError("原始 MAT 的标签或 SNR 与固定测试记录不一致。")
    waves = np.ascontiguousarray(raw[:, :, 0, :][:, :, ids].transpose(2, 0, 1), dtype=np.float32)
    waves.setflags(write=False)
    return waves


def complex_rms(signal):
    return np.sqrt(np.mean(signal[0] ** 2 + signal[1] ** 2))


def normalize_waveform(signal):
    return signal / max(float(complex_rms(signal)), 1e-6)


def add_noise(signal, power_ratio_db, sample_id):
    """Use a fixed noise realization so changing the slider only changes its power."""
    generator = np.random.default_rng(int(sample_id))
    noise = generator.standard_normal(signal.shape).astype(np.float32)
    noise_rms = complex_rms(signal) * 10 ** (-power_ratio_db / 20)
    return signal + noise * (noise_rms / complex_rms(noise))


@st.cache_resource(max_entries=8)
def checkpoint(name, file_version):
    path = result_folder(name) / "best_model.pt"
    return torch.load(path, map_location="cpu", weights_only=True)


@st.cache_data(max_entries=64, show_spinner=False)
def infer(name, signal, file_version, include_conv_response=False):
    saved = checkpoint(name, file_version)
    model = build_variant(name).to("cpu")
    model.load_state_dict(saved["state_dict"])
    model.eval()
    inputs = torch.as_tensor(normalize_waveform(signal), dtype=torch.float32)
    views = {}
    handles = []

    def capture(output, key, module_type):
        if module_type == "conv":
            # 卷积块输出为 [B, C, T, 2]，图中展示最后一维的平均激活。
            output = output[0].abs().mean(dim=-1)
        elif module_type == "lstm":
            output = output[0][0].transpose(0, 1)
        elif module_type == "conv_response":
            # 首层卷积在 BN、ReLU 和池化之前的响应，取输出宽度方向第 0 列。
            output = output[0, :, :, 0]
        else:
            output = output[0]
        views[key] = output.cpu().numpy().copy()

    def observe(layer, key, module_type):
        handles.append(layer.register_forward_hook(
            lambda _layer, _args, output: capture(output, key, module_type)
        ))

    _, use_se, use_lstm = VARIANTS[name]
    try:
        for index, layer in enumerate(model.features, start=1):
            observe(layer, f"卷积块 {index}", "conv")
        if include_conv_response:
            observe(model.features[0].block[0], "首层卷积响应", "conv_response")
        if use_se:
            observe(model.se.gate, "SE 权重", "se")
        if use_lstm:
            observe(model.classifier.readout, "LSTM 隐藏状态", "lstm")
        with torch.inference_mode():
            probabilities = model(inputs[None, ...]).softmax(dim=1)[0].numpy()
    finally:
        for handle in handles:
            handle.remove()
    return probabilities, views, saved["epoch"]
