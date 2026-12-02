# Assignment 2: Walking MPC

`model_predictive_control.py` 已完成预测矩阵、四项代价、ZMP 与落脚约束、
问题组装和滚动控制。`gait.py` 与 `walking_robot.py` 使用原始实现。
控制周期、预测长度、权重、物理边界和结果评分标准均保留作业设置。

## 运行

所有命令均从本份 `Open_Duck_Playground` 工程根目录运行。
当前机器可使用 `conda activate fingervip`；已验证的版本为
NumPy 1.26.4、SciPy 1.14.1、MuJoCo 3.2.4，环境同时包含 `etils`。

```bash
# 默认恒速：12 秒仿真时间，输出到 outputs/mpc/
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python \
  assignments/assignment_2_mpc/model_predictive_control.py \
  --no-viewer --speed 0.05 --seconds 12 --name mpc

# 变速：1 秒开始 0.03 m/s，5 秒改为 0.08，9 秒改为 0.04
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python \
  assignments/assignment_2_mpc/model_predictive_control.py \
  --no-viewer --profile 1:0.03 5:0.08 9:0.04 \
  --seconds 14 --name speed_schedule

# Linux/Windows 图形窗口；macOS 将 python 换为 mjpython
python assignments/assignment_2_mpc/model_predictive_control.py

# 回归测试
OPENBLAS_NUM_THREADS=1 python -m unittest \
  assignments.assignment_2_mpc.test_model_predictive_control -v
```

窗口内 Up/Down 每次调速 0.01 m/s，Space 设为 0.01 m/s。
窗口模式一直运行到关闭窗口；`--seconds` 只限制无窗口运行。
每次运行写入 `assignments/assignment_2_mpc/outputs/<name>/` 下的
`result.json` 和 `trajectory.csv`；相同名称会覆盖已有结果。

## 数值与版本兼容

- 保留模板的无约束最小二乘及 SLSQP 主路径。SciPy 1.14.1 在支撑边界与
  加速度边界同时激活时可能因约 1e-9 量级的数值冲突而无法收敛。
  仅在 SLSQP 失败或结果不可行时，使用同一目标、同一约束与精确 Hessian
  调用 `trust-constr`。回退结果仍检查原单位下的 1e-8 可行性及最优性；
  不放宽物理边界或评分标准。回退计算可能超过 20 ms，无窗口验证不要求墙钟实时。
- MuJoCo 3.2.4 的 viewer 没有 `set_texts()`；该版本将周期速度打印到终端。
  支持该接口的版本继续使用窗口文字显示，键盘处理保持原逻辑。
- 实测速度只修正新测量到达时的前向速度代价，不覆盖规划状态。
  抬脚高度只在新测量到达时更新，并在两个步子之间保持。

## 已生成结果

| 运行 | 规划速度 RMSE (m/s) | 实测速度 RMSE (m/s) | ZMP 越界 (mm) | 跌倒 | passed |
| --- | ---: | ---: | ---: | --- | --- |
| `mpc`：0.05 m/s，12 s | 0.000413 | 0.004390 | 0 | 否 | true |
| `speed_schedule`：变速，14 s | 0.000646 | 0.010542 | 0 | 否 | true |

以上来自真实 MuJoCo 无窗口仿真。结果文件包含完整精度；书面推导和公式表需另行整理。
