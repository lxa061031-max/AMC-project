# 自动调制识别交互系统：公网部署文件

这是现有答辩系统的部署副本，原页面、模型源码、MAT 数据、最佳权重和测试记录保持原样。
不是重新训练，也没有更改实验结果。没有包含离线 Python 环境和训练恢复检查点。

## 在 Streamlit Community Cloud 部署

1. 在 GitHub 建立仓库，将本文件夹的**内容**上传到仓库根目录，保持目录结构。
2. MAT 文件约 85 MB，不能使用 GitHub 网页上传（网页单文件限制 25 MiB）。使用 GitHub Desktop 或 Git push；本目录各文件均小于 100 MiB，无需 Git LFS。
3. 登录 https://share.streamlit.io/，连接 GitHub，点击 Create app / New app。
4. 选择仓库、实际分支（通常 main）；Main file path 填 `defense_demo/app.py`。
5. Advanced settings 的 Python 选择 3.11。根目录 requirements.txt 声明了依赖。
6. 点击 Deploy，完成后在应用分享设置中设为公开访问，再复制 streamlit.app 链接。

可以先使用私有 GitHub 仓库，并给 Streamlit 授权访问。公开应用与公开源码是两个不同的设置。
请勿上传 Conda 环境、账户令牌或 secrets.toml。

## 用 GitHub Desktop 上传

File → Add local repository → 选择本文件夹；如果提示没有 Git 仓库，点击 create a repository here。
核对准备提交的文件列表，提交后选择 Publish repository，并按需要保留 Keep this code private。
若弹出仓库名称/目录设置，确保 README.md、main.py、requirements.txt 都在仓库根目录，不要多套一层目录。

## 本地查看（可选，不涉及训练）

在已经安装依赖的环境中，切换到本目录：

```bat
python -m streamlit run defense_demo/app.py
```

无需执行 `python main.py`。main.py 只被页面导入用于读取原模型定义，不会启动训练。
云端使用 CPU 进行单样本推理，无需 GPU，不需上传 CUDA 或原 Conda 环境。

## 保留的功能和数据

- 结果总览：CNN、CNN-LSTM、ResNet、Proposed 的原测试记录。
- 在线推理：8 个消融组合的最佳权重；样本筛选、原始误判筛选、额外高斯噪声、I/Q 波形、散点、概率和中间特征。
- 结构与消融：全部 8 组合的原测试结果及结构图。
- 3D 模型动画：卷积、SE、LSTM 的实际激活展示。
- 原 MAT 文件完整保留，并沿用原有 SHA-256、测试索引、标签和 SNR 校验。
- CNN、CNN-LSTM、ResNet 在原页面仅展示已保存的结果，并不用于在线推理，因此无需复制它们的权重。

## 核对与限制

`deployment_manifest.json` 记录所有从原项目复制的文件哈希；页面源码和模型源码没有改动。
依赖使用独立云环境；不会修改本机训练环境。已通过本机 Streamlit AppTest：结果总览、在线推理、结构与消融，以及卷积、SE、LSTM 三类动画页面。没有启动训练或网页服务器。尚未上传 GitHub 或在真实 Community Cloud 环境验证。检查结束时出现本机临时目录清理权限提示，不影响上述页面断言通过。
云端资源有限；多人同时推理、首次启动和 3D 图表生成可能较慢。实际构建结果以云端部署日志为准。
正式上线后，更新绑定的 GitHub 分支即可触发 Streamlit 同步部署。

参考：https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
GitHub 文件限制：https://docs.github.com/en/repositories/working-with-files/managing-files/adding-a-file-to-a-repository
