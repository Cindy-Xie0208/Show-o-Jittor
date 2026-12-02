# 2026-11-29 Show-o-Jittor 交付

[下载交付 ZIP](Show-o-Jittor-delivery-20261129.zip)。包内附复现说明、源码、历次检查总表、实验摘要和 SHA256 清单。

`Show-o-Jittor-delivery-20261129.zip` 的 SHA256 为 `b2667ef23a18b866593588cbbc2d10cb5e1f1cdbca24fc402791cf73b4ea7079`。隔离解压后 41 项 CPU 测试通过。

L20 实测 `full-native-512-20261129-025459-711719` 使用本包内的运行代码。原生 T2I 完成 50 步并出图，dog MMU 的 64 个回答 token 与 PyTorch 参考全等，同码 MagViT 解码在原容差下零超限。

T2I 第 25 步在 1024 个位置中有一处 top-1 不同，功能标记为 `False`，退出码为 `2`。六次同输入前向抽查有四次逐元素容差通过。历史原生整模的 78–79/83 作为数值对照。数据摘录见包内 `results/summary/numerical-alignment-20261129/key_events.jsonl`。
