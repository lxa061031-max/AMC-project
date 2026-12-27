"""Interactive 3-D views of the activations captured from the proposed model."""

import numpy as np
import plotly.graph_objects as go

TEAL = "#14685E"
AMBER = "#AB6329"
BLUE = "#5462A2"


def animated_figure(initial, frames, labels, scene, duration):
    scrub = {"frame": {"duration": 0, "redraw": True},
             "transition": {"duration": 0}, "mode": "immediate"}
    figure = go.Figure(data=initial, frames=frames)
    figure.update_layout(
        height=535,
        scene=scene,
        uirevision="module-camera",
        sliders=[{
            "x": 0.20, "len": 0.78, "y": 0, "currentvalue": {"prefix": "进度 · "},
            "steps": [
                {"method": "animate", "label": label, "args": [[frame.name], scrub]}
                for frame, label in zip(frames, labels)
            ],
        }],
        updatemenus=[{
            "type": "buttons", "direction": "left", "showactive": False,
            "x": 0, "xanchor": "left", "y": 0, "yanchor": "top",
            "buttons": [
                {"label": "播放", "method": "animate", "args": [None, {
                    **scrub, "frame": {"duration": duration, "redraw": True}, "fromcurrent": True,
                }]},
                {"label": "暂停", "method": "animate", "args": [[None], scrub]},
            ],
        }],
    )
    return figure


def convolution_figure(signal, response, time_kernel):
    length = signal.shape[1]
    times = list(range(length))
    half_width = time_kernel // 2
    padded = np.pad(signal, ((0, 0), (half_width, half_width)))
    inputs = [
        go.Scatter3d(
            x=times, y=[index] * length, z=branch.tolist(), mode="lines",
            name=name, line={"color": color, "width": 4},
        )
        for index, (branch, name, color) in enumerate(zip(signal, ("I", "Q"), (TEAL, AMBER)))
    ]
    inputs.append(go.Scatter3d(
        x=times, y=[2] * length, z=response.tolist(), mode="lines",
        name="该通道的卷积响应", line={"color": BLUE, "width": 4},
    ))

    def window_at(t):
        window = list(range(t - half_width, t + half_width + 1))
        return [
            go.Scatter3d(
                x=window + [None] + window,
                y=[0] * time_kernel + [None] + [1] * time_kernel,
                z=padded[0, t:t + time_kernel].tolist() + [None]
                + padded[1, t:t + time_kernel].tolist(),
                mode="lines+markers", marker={"size": 5, "color": "#E08A24"},
                line={"width": 7, "color": "#E08A24"}, name="当前窗口",
            ),
            go.Scatter3d(
                x=[t], y=[2], z=[float(response[t])], mode="markers",
                marker={"size": 7, "color": BLUE}, showlegend=False,
                hovertemplate="时间 %{x} · 卷积响应 %{z:.3f}<extra></extra>",
            ),
        ]

    frames = [go.Frame(name=str(t), data=window_at(t), traces=[3, 4]) for t in times]
    limit = 1.07 * max(float(np.abs(signal).max()), float(np.abs(response).max()), 1e-6)
    return animated_figure(
        inputs + window_at(0), frames, [str(t) for t in times],
        {"xaxis": {"title": "时间位置", "range": [-half_width, length - 1 + half_width]},
         "yaxis": {"title": "", "tickvals": [0, 1, 2], "ticktext": ["I", "Q", "卷积响应"],
                   "range": [-0.4, 2.4]},
         "zaxis": {"title": "幅度 / 响应", "range": [-limit, limit]},
         "aspectratio": {"x": 2.5, "y": 1, "z": 1}},
        duration=85,
    )


def se_figure(before, weights, channels):
    length = before.shape[1]
    peak = max(float(before.max()), 1e-6)
    selected = weights[channels, None]

    def surface(progress):
        scaled = before * (1 + progress * (selected - 1))
        return go.Surface(
            x=list(range(length)), y=channels.tolist(), z=scaled.tolist(),
            colorscale=["#ECF4F1", TEAL], cmin=0, cmax=peak, showscale=False,
            hovertemplate="时间 %{x} · 通道 %{y}<br>激活 %{z:.3f}<extra></extra>",
        )

    blend = np.linspace(0, 1, 11)
    labels = ["缩放前", *[f"{v:.0%}" for v in blend[1:-1]], "缩放后"]
    frames = [go.Frame(name=str(i), data=[surface(v)], traces=[0]) for i, v in enumerate(blend)]
    return animated_figure(
        [surface(0)], frames, labels,
        {"xaxis": {"title": "时间位置", "range": [0, length - 1]},
         "yaxis": {"title": "卷积通道", "range": [int(channels[0]), int(channels[-1])]},
         "zaxis": {"title": "通道激活", "range": [0, peak * 1.05]},
         "aspectratio": {"x": 1.75, "y": 1.2, "z": 1}},
        duration=165,
    )


def lstm_figure(hidden, units):
    length = hidden.shape[1]
    limit = max(float(np.abs(hidden).max()), 1e-6)
    y = units.tolist()
    times = list(range(1, length + 1))

    def states_through(t):
        visible = [row[:t].tolist() + [None] * (length - t) for row in hidden]
        return [
            go.Surface(
                x=times, y=y, z=visible, colorscale="RdBu", cmin=-limit, cmax=limit,
                showscale=False, connectgaps=False,
                hovertemplate="第 %{x} 步 · 单元 %{y}<br>隐藏状态 %{z:.3f}<extra></extra>",
            ),
            go.Scatter3d(
                x=[t] * len(y), y=y, z=hidden[:, t - 1].tolist(),
                line={"color": AMBER, "width": 6}, marker={"size": 3, "color": AMBER},
                mode="lines+markers", showlegend=False,
                hovertemplate="当前第 %{x} 步 · 单元 %{y}<br>隐藏状态 %{z:.3f}<extra></extra>",
            ),
        ]

    frames = [go.Frame(name=str(t), data=states_through(t), traces=[0, 1]) for t in times]
    return animated_figure(
        states_through(1), frames, [str(t) for t in times],
        {"xaxis": {"title": "时间步", "range": [1, length]},
         "yaxis": {"title": "隐藏单元", "range": [y[0], y[-1]]},
         "zaxis": {"title": "隐藏状态", "range": [-limit * 1.05, limit * 1.05]},
         "aspectratio": {"x": 1.75, "y": 1.2, "z": 1}},
        duration=190,
    )
