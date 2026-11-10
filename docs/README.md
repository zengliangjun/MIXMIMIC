# MIXMIMIC 设计文档

把 supermimic_vibed / InstantTrack / blinkmimic / xmimic / NablaMimic 五个 SuperMimic 系列实现，收敛为一套「mjlab 风格 + 模块化可配置」的统一训练框架。

## 文档索引

| 文档 | 内容 | 状态 |
|---|---|---|
| [00_architecture.md](./00_architecture.md) | 整体架构：三层架构、mjlab 风格四机制、核心创新「双态 term」、目录结构、配置分层、可插拔注册表、设计原则 | 设计稿 v1 |
| [01_roadmap.md](./01_roadmap.md) | 4 期实施路线图（Phase 0 抽骨架 → Phase 1 可配置 → Phase 2 可插拔算法 → Phase 3 多后端），每期可运行 checkpoint + 验收标准 | 设计稿 v1 |
| [02_module_spec.md](./02_module_spec.md) | 模块接口规范：目录树、State/Motion/Transition 数据契约、各模块接口签名、双态 Term 契约、L2 注册表 Protocol、Config 分层结构、等价性测试规范、禁止事项 | 设计稿 v1 |
| [03_migration_mapping.md](./03_migration_mapping.md) | 5 个现有项目到新架构的迁移映射：文件搬运表、flag→preset 翻译表、全局注入去留、checkpoint 兼容、已知差异、迁移顺序 | 设计稿 v1 |

## 阅读顺序

1. 先读 `00_architecture.md` 建立整体认知；
2. 再读 `02_module_spec.md` 确认接口细节（Phase 0 开工依据）；
3. `01_roadmap.md` 看分期计划；
4. `03_migration_mapping.md` 迁移时对照执行。

## 快速回顾：一句话设计

> mjlab 已经给了「目录组织 + term 组合 + cfg 继承覆盖 + registry 装配」的骨架；我们做的唯一一件核心事，是把 SuperMimic 特有的「MDP 头必须能脱离 env 在想象里复用」做成**双态 term**，再把动力学/梯度/执行后端做成 preset 可选的注册表条目——5 个项目收敛成「1 个骨架 + 1 个 task 目录 + 若干 preset」。

## 环境

- 主环境（Phase 0–2，torch 栈）：`conda activate mjlab_py313`（python 3.13 + **mjlab==1.3.0** + torch 2.10.0+cu128 + mujoco-warp）
- JAX 后端（Phase 3）：待定独立 env
- 非交互 shell 激活：`source /home/lyenbot/miniconda3/etc/profile.d/conda.sh && conda activate mjlab_py313`
- **版本已锁定**：`mjlab` 及数值关键依赖 pin 在 `requirements-lock.txt`（单一权威来源）；`import mimicore` 会自动断言，不符则启动失败。校验当前环境：`bash scripts/verify_env.sh`（依据见 `03_migration_mapping.md §1.1`）。
