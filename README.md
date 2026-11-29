# pairwise-sky-lantern

## 领域

游戏、图形与多媒体

## 主题

孔明灯的火焰子步与透光分层

## 说明

火焰按子步采样、透光按深度分层排序、光源池按代际清理。

初始状态下 `graphics/skylantern.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
