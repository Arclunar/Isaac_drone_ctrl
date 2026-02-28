# Changelog

## 2026-02-28

### Fixed
- **test_policy.py**: 修复观测解析顺序错误 — `parse_observation_terms` 使用 `dir()` 遍历属性（字母序），导致与观测张量的实际拼接顺序（定义序）不匹配，所有 ROS2 发布的观测数据索引错位。改用 `__dataclass_fields__` 保留定义顺序。
- **test_policy.py**: 修复 `obs_dim_map` 中 `'actions'` 应为 `'last_actions'`，导致该观测项被跳过、总维度不一致。同步修复 `name_map`。
- **observations.py**: 对 `projected_gravity_b` 返回值进行 L2 归一化，确保输出为单位向量。

### Improved
- **train.py**: 在脚本启动时设置 `os.umask(0o000)`，使 Docker root 用户创建的日志文件对宿主机普通用户可读写删除。
- **train.py**: 用 `try/finally` 包裹 `runner.learn`，确保训练中断时 `make_world_writable` 仍会执行。
- **clean_logs_gui.py**: 删除权限不足时自动退出 TUI、调用 `sudo rm -rf` 让用户输入密码，完成后恢复界面。
- **clean_logs_gui.py**: 支持进入子目录浏览和删除文件/目录，vim 风格导航（`h`/`l`/`←`/`→`），同时显示 📁 目录和 📄 文件。
