# 无人机位置控制强化学习项目 Justfile
# 使用方法: just <command>
# shell设置
set shell := ['bash', '-ic']

# =============================================================================
# 标准位置控制环境
# =============================================================================


python:
    @echo "🔍 正在使用的Python解释器路径："
    python

python3:
    @echo "🔍 正在使用的Python3解释器路径："
    python3

whichpython3:
    @echo "🔍 Python3解释器位置："
    which python3

# 训练标准位置控制环境（生产配置）
train-posctrl:
    @echo "🚁 开始训练标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --headless --num_envs 4096

train-posctrl-gui num_envs="512":
    @echo "🚁 开始训练标准位置控制环境（GUI模式）..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --num_envs {{num_envs}}


# 测试标准位置控制环境
play-posctrl:
    @echo "🎯 测试标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Play-v0 --num_envs 10

# 调试模式训练标准环境
train-posctrl-debug:
    @echo "🔧 调试模式训练标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --num_envs 64 --max_iterations 1000

# =============================================================================
# 域随机化位置控制环境
# =============================================================================

# 训练域随机化位置控制环境
train-random:
    @echo "🎲 开始训练域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-Randomized-v0 --headless --num_envs 4096

# 测试域随机化位置控制环境
test-random:
    @echo "🎲 测试域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Randomized-Play-v0 --num_envs 1

# 调试模式训练域随机化环境
train-random-debug:
    @echo "🔧 调试模式训练域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-Randomized-v0 --num_envs 64 --max_iterations 1000

# =============================================================================
# 批量训练和测试
# =============================================================================

# 训练所有环境
train-all:
    @echo "🚀 开始训练所有环境..."
    @echo "1️⃣ 训练标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --headless --num_envs 2048 --max_iterations 10000
    @echo "2️⃣ 训练域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-Randomized-v0 --headless --num_envs 2048 --max_iterations 10000
    @echo "✅ 所有训练完成！"

# 测试所有环境
test-all:
    @echo "🧪 开始测试所有环境..."
    @echo "1️⃣ 测试标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Play-v0 --num_envs 1 --num_episodes 5
    @echo "2️⃣ 测试域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Randomized-Play-v0 --num_envs 1 --num_episodes 5
    @echo "✅ 所有测试完成！"

# 快速测试所有环境
test-all-quick:
    @echo "⚡ 快速测试所有环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Play-v0 --num_episodes 2 --headless
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Randomized-Play-v0 --num_episodes 2 --headless
    @echo "✅ 快速测试完成！"

# =============================================================================
# 高级训练选项
# =============================================================================

# 长时间训练标准环境
train-pos-long:
    @echo "⏰ 长时间训练标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --headless --num_envs 4096 --max_iterations 50000

# 长时间训练域随机化环境
train-random-long:
    @echo "⏰ 长时间训练域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-Randomized-v0 --headless --num_envs 4096 --max_iterations 50000

# 多GPU训练标准环境
train-pos-multi:
    @echo "🔀 多GPU训练标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --headless --num_gpus 4 --num_envs 8192

# 多GPU训练域随机化环境
train-random-multi:
    @echo "🔀 多GPU训练域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-Randomized-v0 --headless --num_gpus 4 --num_envs 8192

# =============================================================================
# 性能测试和基准
# =============================================================================

# 运行性能基准测试
benchmark:
    @echo "📊 运行性能基准测试..."
    @echo "1️⃣ 标准位置控制环境基准..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Play-v0 --num_episodes 10 --headless
    @echo "2️⃣ 域随机化位置控制环境基准..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Randomized-Play-v0 --num_episodes 10 --headless
    @echo "✅ 基准测试完成！"

# 域随机化鲁棒性测试
robustness-test:
    @echo "🛡️ 域随机化鲁棒性测试..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Randomized-Play-v0 --num_episodes 50 --headless

# 对比测试
compare-envs:
    @echo "⚖️ 环境对比测试..."
    @echo "使用标准环境训练的模型测试域随机化环境..."
    @echo "这里需要加载标准环境训练的模型并在随机化环境中测试"

# =============================================================================
# 实用工具和环境检查
# =============================================================================

# 清理日志和缓存
clean:
    @echo "🧹 清理日志和缓存文件..."
    rm -rf logs/*/
    rm -rf outputs/*/
    rm -rf __pycache__/
    rm -rf **/__pycache__/
    rm -rf **/*/__pycache__/
    find . -name "*.pyc" -delete 2>/dev/null || true
    find . -name "*.pyo" -delete 2>/dev/null || true
    @echo "✅ 清理完成！"

# 检查环境配置
check-env:
    @echo "🔍 检查环境配置..."
    @echo "Python环境:"
    @python --version 2>/dev/null || echo "Python未找到"
    @echo "PyTorch:"
    @python -c "import torch; print('PyTorch版本:', torch.__version__); print('CUDA可用:', torch.cuda.is_available())" 2>/dev/null || echo "PyTorch未安装"
    @echo "Isaac Lab:"
    @python -c "import isaaclab; print('Isaac Lab版本:', isaaclab.__version__)" 2>/dev/null || echo "Isaac Lab未安装"
    @echo "GPU数量:"
    @python -c "import torch; print('GPU数量:', torch.cuda.device_count())" 2>/dev/null || echo "无法检测GPU"

# 列出所有可用环境
list-envs:
    @echo "📋 所有可用环境："
    @echo ""
    @echo "🎯 标准位置控制环境:"
    @echo "  • Isaac-Drone-Position-Control-v0 (训练)"
    @echo "  • Isaac-Drone-Position-Control-Play-v0 (测试)"
    @echo ""
    @echo "🎲 域随机化位置控制环境:"
    @echo "  • Isaac-Drone-Position-Control-Randomized-v0 (训练)"
    @echo "  • Isaac-Drone-Position-Control-Randomized-Play-v0 (测试)"
    @echo ""
    @echo "🏎️ 无人机竞速环境:"
    @echo "  • Isaac-Drone-Racer-v0 (训练)"
    @echo "  • Isaac-Drone-Racer-Play-v0 (测试)"
    @echo ""
    @echo "📍 无人机悬停环境:"
    @echo "  • Isaac-Drone-Hover-v0 (训练)"
    @echo "  • Isaac-Drone-Hover-Play-v0 (测试)"

# 快速开始指南
quickstart:
    @echo "🚀 快速开始指南："
    @echo ""
    @echo "1️⃣ 检查环境: just check-env"
    @echo "2️⃣ 列出环境: just list-envs"
    @echo "3️⃣ 训练标准环境: just train-pos-debug"
    @echo "4️⃣ 测试标准环境: just test-pos"
    @echo "5️⃣ 训练域随机化: just train-random-debug"
    @echo "6️⃣ 测试域随机化: just test-random"
    @echo ""
    @echo "📖 详细文档请查看: cat DOMAIN_RANDOMIZATION.md"

# =============================================================================
# 录制和可视化
# =============================================================================

# 录制训练视频
record-video:
    @echo "📹 录制训练视频..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Play-v0 --video --num_episodes 1

# 录制域随机化视频
record-video-random:
    @echo "📹 录制域随机化训练视频..."
    python {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Randomized-Play-v0 --video --num_episodes 1

# 录制对比视频
record-comparison:
    @echo "📹 录制对比视频..."
    @echo "录制标准环境和域随机化环境的对比..."

# =============================================================================
# 项目信息
# =============================================================================

# 显示项目信息
info:
    @echo "🚁 无人机位置控制强化学习项目"
    @echo "=========================================="
    @echo "📋 特性："
    @echo "  • 标准位置控制训练"
    @echo "  • 全面的域随机化"
    @echo "  • 多GPU训练支持"
    @echo "  • 完整的测试套件"
    @echo "  • 详细的文档"
    @echo ""
    @echo "🛠️ 框架："
    @echo "  • Isaac Lab"
    @echo "  • RSL RL强化学习库"
    @echo "  • PyTorch"
    @echo "  • Gymnasium"
    @echo ""
    @echo "📖 使用 'just help' 查看所有命令"

# =============================================================================
# 原有命令兼容性
# =============================================================================

# 原有训练命令（保持兼容性）
train:
    @echo "🚁 原有训练命令（标准位置控制环境）..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --headless --num_envs 4096

# 原有测试训练命令
test-train:
    @echo "🎯 原有测试训练命令..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --num_envs 5

# 原有测试命令
test:
    @echo "🎯 原有测试命令..."
    python3 {{justfile_directory()}}/scripts/rsl_rl/play.py --task Isaac-Drone-Position-Control-Play-v0 --num_envs 1

# =============================================================================
# 实用别名
# =============================================================================

# 常用命令别名
t-pos:
    @echo "🚁 开始训练标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --headless --num_envs 4096

t-ran:
    @echo "🎲 开始训练域随机化位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-Randomized-v0 --headless --num_envs 4096

tp:
    @echo "🔧 调试模式训练标准位置控制环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-v0 --num_envs 64 --max_iterations 1000

tr:
    @echo "🔧 调试模式训练域随机化环境..."
    python {{justfile_directory()}}/scripts/rsl_rl/train.py --task Isaac-Drone-Position-Control-Randomized-v0 --num_envs 64 --max_iterations 1000

# =============================================================================
# Tensorboard 可视化和监控
# =============================================================================

# 自动监控最新训练日志
tb:
    @echo "📊 自动监控最新训练日志..."
    python {{justfile_directory()}}/tb_monitor.py

# 监控最新日志（自定义端口）
tb-port port="6006":
    @echo "📊 监控最新训练日志 (端口: {{port}})..."
    python {{justfile_directory()}}/tb_monitor.py --port {{port}}

# 监控指定日志目录
tb-dir logdir:
    @echo "📊 监控指定日志目录: {{logdir}}..."
    python {{justfile_directory()}}/tb_monitor.py --logdir {{logdir}}

# 列出所有可用日志目录
tb-list:
    @echo "📋 列出所有可用日志目录..."
    python {{justfile_directory()}}/tb_monitor.py --list

# 监控无人机竞速训练日志
tb-racer:
    @echo "🏁 监控无人机竞速训练日志..."
    python {{justfile_directory()}}/tb_monitor.py --pattern "**/drone_racer/*"

# 监控位置控制训练日志
tb-posctrl:
    @echo "🎯 监控位置控制训练日志..."
    python {{justfile_directory()}}/tb_monitor.py --pattern "**/drone_position_control/*"

# 监控RSL RL训练日志
tb-rslrl:
    @echo "🚀 监控RSL RL训练日志..."
    python {{justfile_directory()}}/tb_monitor.py --pattern "logs/rsl_rl/**/*"

# 远程访问tensorboard（0.0.0.0）
tb-remote port="6006":
    @echo "🌐 启动远程tensorboard (端口: {{port}})..."
    python {{justfile_directory()}}/tb_monitor.py --host 0.0.0.0 --port {{port}}

# 预览将要删除的日志目录
tb-cleanup-dry-run:
    @echo "🔍 预览将要删除的日志目录..."
    python {{justfile_directory()}}/tb_monitor.py --cleanup-dry-run

# 清理旧日志（保留最新的）
tb-cleanup:
    @echo "🧹 清理旧日志目录（保留最新的）..."
    python {{justfile_directory()}}/tb_monitor.py --cleanup

# 强制清理旧日志（跳过确认）
tb-cleanup-force:
    @echo "🗑️ 强制清理旧日志目录（跳过确认）..."
    python {{justfile_directory()}}/tb_monitor.py --cleanup --force

# 清理时保留最新N个日志
tb-cleanup-keep count="1":
    @echo "🧹 清理旧日志目录（保留最新的 {{count}} 个）..."
    python {{justfile_directory()}}/tb_monitor.py --cleanup --keep {{count}}

# 清理竞速训练日志
tb-cleanup-racer:
    @echo "🏁 清理竞速训练旧日志..."
    python {{justfile_directory()}}/tb_monitor.py --cleanup --pattern "**/drone_racer/*"

# 清理位置控制训练日志
tb-cleanup-posctrl:
    @echo "🎯 清理位置控制训练旧日志..."
    python {{justfile_directory()}}/tb_monitor.py --cleanup --pattern "**/drone_position_control/*"

# 清理所有训练日志
tb-cleanup-all:
    @echo "🗂️ 清理所有训练旧日志..."
    python {{justfile_directory()}}/tb_monitor.py --cleanup --pattern "**/*"

# 完全清空所有日志目录
tb-clean-all:
    @echo "🗑️ 完全清空所有日志目录..."
    rm -rf logs/*/
    @echo "✅ 所有日志目录已清空！"

# 清空指定类型的日志
tb-clean-racer:
    @echo "🏁 清空竞速训练日志..."
    rm -rf logs/**/drone_racer/*/
    @echo "✅ 竞速训练日志已清空！"

# 清空位置控制日志
tb-clean-posctrl:
    @echo "🎯 清空位置控制训练日志..."
    rm -rf logs/**/drone_position_control/*/
    @echo "✅ 位置控制训练日志已清空！"

# 查看日志目录大小
tb-size:
    @echo "📊 查看日志目录大小..."
    @echo "logs目录大小:"
    du -sh logs/ 2>/dev/null || echo "logs目录不存在"
    @echo ""
    @echo "各子目录大小:"
    du -sh logs/*/* 2>/dev/null || echo "没有日志子目录"

# 原有tensorboard命令（保持兼容性）
tensorboard:
    @echo "📊 启动tensorboard查看训练日志..."
    python {{justfile_directory()}}/tb_monitor.py