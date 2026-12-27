"""Run from this directory with: python -m streamlit run app.py"""

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from model_animation import convolution_figure, lstm_figure, se_figure
from project_data import (
    CLASSES, COMPARISON, MAT_PATH, PLOT_IMAGE, VARIANTS, add_noise,
    infer, normalize_waveform, predictions, result_folder, test_metrics, test_waveforms,
)

TITLE = "自动调制识别实验台"
COLORS = ["#14685E", "#AB6329", "#5462A2", "#9F4963"]
MODULES = ("多尺度卷积", "SE 注意力", "LSTM")
ALL_SNR = "全部 SNR"
CHART_CONFIG = {"displaylogo": False, "scrollZoom": False}
SAMPLE_HELP = (
    "编号是该条信号在原始 MAT 数据集里的索引，从 0 开始。"
    "例如 #55678 对应原始数据第 55,679 条信号。"
    "每条样本包含 I、Q 各 128 个采样点，筛选类别或 SNR 时编号依然固定。"
)


def show_chart(figure, description, *, animated=False):
    # Plotly 用 JSON 传递图表数据，兼容本机训练环境的 NumPy 1.x。
    figure.update_layout(
        margin={"l": 8, "r": 8, "t": 12, "b": 68 if animated else 8},
        legend={"orientation": "h", "y": 1.03, "yanchor": "bottom"},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(figure, width="stretch", config=CHART_CONFIG, alt=description)


def snr_label(value):
    return ALL_SNR if value is None else f"{value} dB"


def choose_snr(levels, key):
    choices = [ALL_SNR, *[f"{value} dB" for value in levels]]
    selected = st.selectbox("测试范围", choices, key=key)
    return None if selected == ALL_SNR else int(selected.split()[0])


def accuracy_figure(levels, selected):
    figure = go.Figure()
    for (name, label), color in zip(COMPARISON.items(), COLORS):
        figure.add_scatter(
            x=levels, y=[test_metrics(name, level)[0]["accuracy"] for level in levels],
            name=label, mode="lines+markers", line={"color": color, "width": 2.5},
            hovertemplate="%{x} dB · %{y:.2%}",
        )
    if selected is not None:
        figure.add_vline(x=selected, line_dash="dash", line_color="#6A797A")
    figure.update_layout(
        height=345, xaxis_title="原始 SNR (dB)", yaxis_title="测试准确率",
        yaxis={"range": [0, 1], "tickformat": ".0%"},
    )
    return figure


def confusion_figure(matrix):
    fractions = matrix / np.maximum(matrix.sum(axis=1, keepdims=True), 1)
    figure = go.Figure(go.Heatmap(
        x=list(CLASSES), y=list(CLASSES), z=fractions.tolist(), customdata=matrix.tolist(),
        zmin=0, zmax=1, colorscale=["#F0F6F5", "#14685E"], showscale=False, xgap=1, ygap=1,
        hovertemplate="真实：%{y}<br>预测：%{x}<br>%{customdata} 个 · %{z:.2%}<extra></extra>",
    ))
    for i, actual in enumerate(CLASSES):
        for j, predicted in enumerate(CLASSES):
            fraction = fractions[i, j]
            figure.add_annotation(
                x=predicted, y=actual, text=f"{fraction:.0%}", showarrow=False,
                font={"color": "white" if fraction >= 0.55 else "#162C2D", "size": 12},
            )
    figure.update_layout(
        height=345, xaxis_title="预测类别", yaxis_title="真实类别", yaxis_autorange="reversed",
    )
    return figure


def overview(levels):
    with st.container(horizontal=True, gap="medium"):
        name = st.selectbox("查看模型", tuple(COMPARISON), index=3, format_func=COMPARISON.__getitem__)
        level = choose_snr(levels, "overview_snr")
    metrics, matrix = test_metrics(name, level)
    cards = st.columns(3)
    cards[0].metric("准确率", f"{metrics['accuracy']:.2%}", border=True)
    cards[1].metric("宏平均 F1", f"{metrics['f1']:.4f}", border=True)
    cards[2].metric("测试样本", f"{matrix.sum():,}", border=True)

    curve, confusion = st.columns([1.23, 1], gap="medium")
    with curve, st.container(border=True):
        st.subheader("各 SNR 下的识别率")
        show_chart(accuracy_figure(levels, level), "四种模型的准确率随测试信噪比变化")
    with confusion, st.container(border=True):
        st.subheader(f"{COMPARISON[name]} 混淆矩阵")
        show_chart(confusion_figure(matrix), "真实类别与预测类别的行归一化混淆矩阵")
    st.caption("曲线和混淆矩阵来自种子 2 的固定测试集。矩阵百分比以真实类别为分母。")


def iq_charts(wave, limit):
    indices = list(range(wave.shape[-1]))
    axis_range = [-limit, limit]
    waveform = go.Figure()
    for values, branch, color in zip(wave, ("I", "Q"), COLORS):
        waveform.add_scatter(
            x=indices, y=values.tolist(), name=branch, mode="lines",
            line={"color": color, "width": 1.7}, hovertemplate="采样点 %{x} · %{y:.4f}",
        )
    waveform.update_layout(height=292, xaxis_title="采样点", yaxis_title="幅度", yaxis_range=axis_range)
    constellation = go.Figure(go.Scatter(
        x=wave[0].tolist(), y=wave[1].tolist(), customdata=indices, mode="markers",
        marker={"color": indices, "colorscale": "Viridis", "size": 7, "opacity": 0.78,
                "showscale": True, "colorbar": {"title": "采样点"}},
        hovertemplate="采样点 %{customdata}<br>I %{x:.4f}<br>Q %{y:.4f}<extra></extra>",
    ))
    constellation.update_layout(
        height=292, xaxis={"title": "I", "range": axis_range, "constrain": "domain"},
        yaxis={"title": "Q", "range": axis_range, "scaleanchor": "x", "scaleratio": 1},
    )
    return waveform, constellation


def probabilities_figure(values):
    order = np.argsort(values).tolist()
    figure = go.Figure(go.Bar(
        x=[float(values[i]) for i in order], y=[CLASSES[i] for i in order], orientation="h",
        marker_color=["#A9C5C0"] * (len(order) - 1) + [COLORS[0]],
        hovertemplate="%{y} · %{x:.2%}<extra></extra>",
    ))
    figure.update_layout(
        height=245, xaxis={"title": "Softmax 概率", "range": [0, 1], "tickformat": ".0%"},
    )
    return figure


def activation_figure(name, values):
    if values.ndim == 1:
        figure = go.Figure(go.Bar(
            x=list(range(values.size)), y=values.tolist(), marker_color=COLORS[0],
            hovertemplate="通道 %{x} · 权重 %{y:.3f}<extra></extra>",
        ))
        figure.update_layout(height=245, xaxis_title="通道编号", yaxis_title="SE 权重", yaxis_range=[0, 1])
        return figure
    lstm = name == "LSTM 隐藏状态"
    figure = go.Figure(go.Heatmap(
        z=values.tolist(), colorscale="RdBu" if lstm else ["#F0F6F5", COLORS[0]],
        zmid=0 if lstm else None, colorbar={"title": "激活"},
        hovertemplate="时间 %{x} · 单元 %{y}<br>激活 %{z:.3f}<extra></extra>",
    ))
    figure.update_layout(
        height=245, xaxis_title="时间位置", yaxis_title="隐藏单元" if lstm else "特征通道",
    )
    return figure


def model_label(name):
    return "m111 · Proposed" if name == "m111" else name


def live_inference(levels):
    controls = st.columns(3)
    label = controls[0].selectbox("真实类别", CLASSES, index=3)
    level = controls[1].selectbox("原始 SNR", levels, index=levels.index(10), format_func=snr_label)
    name = controls[2].selectbox("推理模型", ("m111", *[v for v in VARIANTS if v != "m111"]),
                                 format_func=model_label)
    record = predictions(name)
    eligible = (record["truth"] == CLASSES.index(label)) & (record["snr"] == level)
    sample_column, filter_column = st.columns([3, 1], vertical_alignment="bottom")
    misclassified = filter_column.toggle("仅看原始误判")
    if misclassified:
        eligible &= record["truth"] != record["prediction"]
    positions = np.flatnonzero(eligible).tolist()
    if not positions:
        st.info("当前类别与 SNR 下无误判样本。关闭筛选即可查看其他样本。")
        return
    position = sample_column.selectbox(
        "测试样本", positions, format_func=lambda i: f"样本 #{record['indices'][i]:05d}",
        help=SAMPLE_HELP,
    )
    st.session_state.last_inference_position = position
    sample_id = int(record["indices"][position])

    with st.container(border=True):
        show_noise = st.toggle("叠加额外高斯噪声")
        if show_noise:
            ratio = st.slider("原波形功率 / 新增噪声功率 (dB)", -12, 28, 8)
            st.caption("滑块调节额外扰动强度。样本的原始 SNR 标签及测试集指标使用原实验记录。")
    mat_stat = MAT_PATH.stat()
    raw = test_waveforms((mat_stat.st_size, mat_stat.st_mtime_ns))[position]
    wave = add_noise(raw, ratio, sample_id) if show_noise else raw
    weight_stat = (result_folder(name) / "best_model.pt").stat()
    confidence, activations, epoch = infer(name, wave, (weight_stat.st_size, weight_stat.st_mtime_ns))
    predicted = CLASSES[int(confidence.argmax())]
    original_prediction = CLASSES[int(record["prediction"][position])]
    cards = st.columns(3)
    cards[0].metric("真实类别", label, border=True)
    cards[1].metric("原实验预测", original_prediction, border=True)
    cards[2].metric("当前推理", predicted, delta=f"Softmax {confidence.max():.1%}",
                    delta_color="off", delta_arrow="off", border=True)
    st.caption(f"样本 #{sample_id:05d} · 原始 SNR {level} dB · 第 {epoch} 轮权重 · 逐样本复数 RMS 归一化")

    limit = max(float(np.abs(raw).max()), float(np.abs(wave).max())) * 1.06
    waveform, constellation = iq_charts(wave, limit)
    left, right = st.columns([1.37, 1], gap="medium")
    with left, st.container(border=True):
        st.subheader("I/Q 波形")
        show_chart(waveform, "所选测试样本的 I 路和 Q 路波形")
    with right, st.container(border=True):
        st.subheader("I/Q 散点")
        show_chart(constellation, "所选测试样本的复平面散点")

    left, right = st.columns([1, 1.37], gap="medium")
    with left, st.container(border=True):
        st.subheader("类别输出")
        show_chart(probabilities_figure(confidence), "当前输入的六类 Softmax 概率")
    with right, st.container(border=True):
        st.subheader("中间特征")
        view = st.selectbox("特征层", tuple(activations), index=len(activations) - 1)
        show_chart(activation_figure(view, activations[view]), f"当前输入在{view}的真实激活")
        note = {
            "SE 权重": "Sigmoid 输出的逐通道缩放系数。",
            "LSTM 隐藏状态": "32 个时间位置的隐藏状态。分类器使用最后一个时间位置。",
        }
        st.caption(note.get(view, "对特征图最后一维取平均，展示通道 × 时间的卷积块激活。"))


def architecture_and_ablation(levels):
    options = st.columns(3)
    bits = tuple(int(column.toggle(label, value=True)) for column, label in zip(options, MODULES))
    name = "m" + "".join(map(str, bits))
    conv, se, lstm = st.columns(3)
    kernel = "3×3 → 5×1 → 3×1" if bits[0] else "3×3 → 3×1 → 3×1"
    with conv, st.container(border=True):
        st.markdown("**卷积特征**")
        st.markdown(kernel)
        st.caption("128 个采样点 → 32 个时间位置")
    with se, st.container(border=True):
        st.markdown("**通道注意力**")
        st.markdown("SE 逐通道重标定" if bits[1] else "直连卷积特征")
        st.caption("32 × 256 时序特征")
    with lstm, st.container(border=True):
        st.markdown("**序列读出**")
        st.markdown("LSTM 最后隐藏状态" if bits[2] else "时间均值池化 + MLP")
        st.caption("128 维表示 → 6 类")

    st.subheader("单模块对照")
    controls = st.columns(2)
    with controls[0]:
        factor = st.selectbox("对照模块", MODULES, index=1)
    with controls[1]:
        level = choose_snr(levels, "ablation_snr")
    index = MODULES.index(factor) + 1
    off, on = (name[:index] + digit + name[index + 1:] for digit in ("0", "1"))
    off_metrics, off_matrix = test_metrics(off, level)
    on_metrics, on_matrix = test_metrics(on, level)
    st.caption(f"当前组合 {model_label(name)} · 配对 {off} → {on} · {snr_label(level)}。其余两个模块取当前组合的设置。")

    q16, q64 = CLASSES.index("QAM16"), CLASSES.index("QAM64")
    table = [
        f"| {factor} | 组合 | 准确率 | 宏平均 F1 | QAM16 → QAM64 | QAM64 → QAM16 |",
        "| :--- | :--- | ---: | ---: | ---: | ---: |",
    ]
    for state, model, metrics, matrix in (
        ("关闭", off, off_metrics, off_matrix), ("开启", on, on_metrics, on_matrix),
    ):
        table.append(
            f"| {state} | {model} | {metrics['accuracy']:.2%} | {metrics['f1']:.4f} "
            f"| {matrix[q16, q64]} / {matrix[q16].sum()} | {matrix[q64, q16]} / {matrix[q64].sum()} |"
        )
    diff = 100 * (on_metrics["accuracy"] - off_metrics["accuracy"])
    st.metric("开启后的准确率变化", f"{diff:+.2f} 个百分点", border=True)
    st.markdown("\n".join(table))
    if PLOT_IMAGE.is_file():
        with st.expander("查看完整模型结构图"):
            st.image(PLOT_IMAGE, width="stretch", alt="完整 CNN–SE–LSTM 模型结构图")


def model_animation(levels):
    st.subheader("一条信号如何经过 CNN–SE–LSTM")
    st.caption("使用完整模型 m111。拖动图形旋转视角，点击「播放」或拉动进度条查看过程。")
    record = predictions("m111")
    previous = st.session_state.get("last_inference_position")
    default_label = int(record["truth"][previous]) if previous is not None else CLASSES.index("QAM16")
    default_level = int(record["snr"][previous]) if previous is not None else 10
    category, snr, sample = st.columns(3)
    label = category.selectbox("真实类别", CLASSES, index=default_label, key="animation_class")
    level = snr.selectbox(
        "原始 SNR", levels, index=levels.index(default_level), format_func=snr_label, key="animation_snr",
    )
    matching = (record["truth"] == CLASSES.index(label)) & (record["snr"] == level)
    positions = np.flatnonzero(matching).tolist()
    if not positions:
        st.info("此类别与 SNR 组合没有可用的测试样本。")
        return
    position = sample.selectbox(
        "测试样本", positions, index=positions.index(previous) if previous in positions else 0,
        format_func=lambda i: f"样本 #{record['indices'][i]:05d}",
        help=SAMPLE_HELP, key="animation_sample",
    )
    module = st.segmented_control(
        "处理阶段", ("卷积", "SE 注意力", "LSTM"), default="卷积", required=True,
    )
    mat_stat = MAT_PATH.stat()
    wave = test_waveforms((mat_stat.st_size, mat_stat.st_mtime_ns))[position]
    weight_stat = (result_folder("m111") / "best_model.pt").stat()
    confidence, views, _ = infer(
        "m111", wave, (weight_stat.st_size, weight_stat.st_mtime_ns), include_conv_response=True,
    )
    prediction = CLASSES[int(confidence.argmax())]
    st.caption(f"原始样本 #{record['indices'][position]:05d} · {label} · {level} dB · 模型预测 {prediction}")

    if module == "卷积":
        st.markdown("**卷积核沿时间滑动，用局部 I/Q 样本计算每个位置的响应。**")
        response = views["首层卷积响应"]
        channel = st.slider("首层输出通道（从 0 开始）", 0, response.shape[0] - 1, 0)
        figure = convolution_figure(normalize_waveform(wave), response[channel], time_kernel=3)
        st.caption(
            "橙色高亮为首层 3×3 卷积核覆盖的 I/Q 采样点。边界用 0 填充。"
            "蓝色展示所选通道在输出宽度第 0 列的响应，取自批量归一化、ReLU 和池化之前。"
            "前三层时间核长度为 3、5、3，两次池化将 128 个位置缩至 32 个。"
        )
    elif module == "SE 注意力":
        st.markdown("**SE 为每个通道计算一个权重，再用该权重缩放这个通道的所有时间位置。**")
        before, weights = views["卷积块 3"], views["SE 权重"]
        channel = st.slider("查看通道权重（从 0 开始）", 0, weights.size - 1, 0)
        start = (channel // 16) * 16
        channels = np.arange(start, start + 16)
        figure = se_figure(before[channels], weights, channels)
        st.caption(
            f"展示通道 {start}–{start + 15}，通道 {channel} 的真实权重为 {weights[channel]:.3f}。"
            "曲面展示宽度平均后的激活，起点和终点对应实际缩放前后，中间帧仅用于过渡。"
        )
    else:
        st.markdown("**LSTM 按顺序处理 32 个时间步，将最后一步的 128 维隐藏状态交给分类器。**")
        hidden = views["LSTM 隐藏状态"]
        start = st.select_slider("隐藏单元组（每组 16 个）", list(range(0, hidden.shape[0], 16)),
                                 format_func=lambda i: f"{i}–{i + 15}")
        units = np.arange(start, start + 16)
        figure = lstm_figure(hidden[units], units)
        st.caption("每一列是一帧真实隐藏状态，橙色线标出当前时间步。图中仅展示所选的 16 个隐藏单元。")
    show_chart(figure, f"{module}的三维动画", animated=True)


st.set_page_config(page_title=TITLE, page_icon=":material/monitoring:", layout="wide")
st.title(TITLE)
st.caption("课题答辩成果展示  ·  CNN–SE–LSTM  ·  RadioML 2016.10b 六分类")
page = st.segmented_control(
    "展示内容", ("结果总览", "在线推理", "结构与消融", "3D 模型动画"),
    default="结果总览", required=True, label_visibility="collapsed",
)

try:
    levels = [int(level) for level in np.unique(predictions("m111")["snr"])]
    if page == "结果总览":
        overview(levels)
    elif page == "在线推理":
        live_inference(levels)
    elif page == "3D 模型动画":
        model_animation(levels)
    else:
        architecture_and_ablation(levels)
except (OSError, ValueError, RuntimeError, KeyError) as exc:
    st.error(str(exc), title="无法读取课题数据或完成推理")
