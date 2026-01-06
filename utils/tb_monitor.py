"""
TensorBoard监控脚本
自动找到最新的日志目录并启动TensorBoard监控
"""

import os
import sys
import subprocess
import argparse
import shutil
from pathlib import Path
from datetime import datetime
import glob


def find_latest_log_dir(base_dir="./logs", pattern="**/drone_pos_ctrl/*"):
    """
    查找最新的日志目录

    Args:
        base_dir: 日志根目录
        pattern: 日志目录匹配模式

    Returns:
        最新的日志目录路径，如果没找到则返回None
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        print(f"❌ 日志目录不存在: {base_path}")
        return None

    # 查找匹配的日志目录
    log_dirs = []
    for pattern_part in pattern.split("**"):
        if pattern_part:
            search_pattern = str(base_path / "**" / pattern_part.strip("/"))
            log_dirs.extend(glob.glob(search_pattern, recursive=True))

    if not log_dirs:
        print(f"❌ 未找到匹配的日志目录，搜索模式: {pattern}")
        return None

    # 转换为Path对象并过滤出目录
    log_dirs = [Path(d) for d in log_dirs if os.path.isdir(d)]

    if not log_dirs:
        print("❌ 未找到有效的日志目录")
        return None

    # 按修改时间排序，获取最新的
    latest_dir = max(log_dirs, key=lambda x: x.stat().st_mtime)

    print(f"✅ 找到最新日志目录: {latest_dir}")
    print(f"📅 修改时间: {datetime.fromtimestamp(latest_dir.stat().st_mtime)}")

    return latest_dir


def list_all_log_dirs(base_dir="./logs", pattern="**/drone_pos_ctrl/*", limit=10):
    """
    列出所有可用的日志目录

    Args:
        base_dir: 日志根目录
        pattern: 日志目录匹配模式
        limit: 最多显示的目录数量
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        print(f"❌ 日志目录不存在: {base_path}")
        return

    print(f"📋 可用的日志目录 (最多显示 {limit} 个):")

    # 查找匹配的日志目录
    log_dirs = []
    for pattern_part in pattern.split("**"):
        if pattern_part:
            search_pattern = str(base_path / "**" / pattern_part.strip("/"))
            log_dirs.extend(glob.glob(search_pattern, recursive=True))

    # 转换为Path对象并过滤出目录
    log_dirs = [Path(d) for d in log_dirs if os.path.isdir(d)]

    if not log_dirs:
        print("❌ 未找到有效的日志目录")
        return

    # 按修改时间排序（最新的在前）
    log_dirs.sort(key=lambda x: x.stat().st_mtime, reverse=True)

    for i, log_dir in enumerate(log_dirs[:limit]):
        mod_time = datetime.fromtimestamp(log_dir.stat().st_mtime)
        rel_path = os.path.relpath(log_dir, base_path)
        print(f"  {i+1:2d}. {rel_path} (修改于: {mod_time})")

    if len(log_dirs) > limit:
        print(f"  ... 还有 {len(log_dirs) - limit} 个目录")


def get_log_dirs_by_type(base_dir="./logs", pattern="**/drone_pos_ctrl/*"):
    """
    按类型分组获取日志目录

    Args:
        base_dir: 日志根目录
        pattern: 日志目录匹配模式

    Returns:
        dict: {类型: [日志目录列表]}
    """
    base_path = Path(base_dir)
    if not base_path.exists():
        return {}

    # 查找匹配的日志目录
    log_dirs = []
    for pattern_part in pattern.split("**"):
        if pattern_part:
            search_pattern = str(base_path / "**" / pattern_part.strip("/"))
            log_dirs.extend(glob.glob(search_pattern, recursive=True))

    # 转换为Path对象并过滤出目录
    log_dirs = [Path(d) for d in log_dirs if os.path.isdir(d)]

    # 按类型分组（基于父目录名）
    log_groups = {}
    for log_dir in log_dirs:
        log_path = Path(log_dir)
        # 提取类型名（倒数第二个目录名）
        if len(log_path.parts) >= 2:
            log_type = log_path.parts[-2]  # 倒数第二个部分作为类型
        else:
            log_type = "unknown"

        if log_type not in log_groups:
            log_groups[log_type] = []
        log_groups[log_type].append(log_path)

    # 每组内按修改时间排序（最新的在前）
    for log_type in log_groups:
        log_groups[log_type].sort(key=lambda x: x.stat().st_mtime, reverse=True)

    return log_groups


def cleanup_old_logs(base_dir="./logs", pattern="**/drone_pos_ctrl/*", keep_count=1, dry_run=False, force=False):
    """
    清理旧日志，保留每组最新的N个日志目录

    Args:
        base_dir: 日志根目录
        pattern: 日志目录匹配模式
        keep_count: 每组保留的日志数量
        dry_run: 是否只预览，不实际删除
        force: 是否跳过确认提示
    """
    log_groups = get_log_dirs_by_type(base_dir, pattern)

    if not log_groups:
        print("❌ 未找到任何日志目录")
        return

    total_to_delete = 0
    delete_list = []

    print(f"🧹 清理日志目录分析 (每组保留最新的 {keep_count} 个):")
    print("-" * 60)

    for log_type, log_dirs in log_groups.items():
        print(f"\n📁 类型: {log_type}")
        print(f"   总日志数: {len(log_dirs)}")

        # 找出需要删除的日志
        to_keep = log_dirs[:keep_count] if len(log_dirs) > keep_count else log_dirs
        to_delete = log_dirs[keep_count:] if len(log_dirs) > keep_count else []

        print(f"   保留: {len(to_keep)} 个")
        for i, log_dir in enumerate(to_keep):
            mod_time = datetime.fromtimestamp(log_dir.stat().st_mtime)
            rel_path = os.path.relpath(log_dir, base_dir)
            print(f"     ✓ {rel_path} (修改于: {mod_time})")

        if to_delete:
            print(f"   删除: {len(to_delete)} 个")
            for i, log_dir in enumerate(to_delete):
                mod_time = datetime.fromtimestamp(log_dir.stat().st_mtime)
                rel_path = os.path.relpath(log_dir, base_dir)
                size_mb = sum(f.stat().st_size for f in log_dir.rglob('*') if f.is_file()) / (1024*1024)
                print(f"     🗑️  {rel_path} (修改于: {mod_time}, 大小: {size_mb:.1f}MB)")

            total_to_delete += len(to_delete)
            delete_list.extend(to_delete)
        else:
            print("   删除: 0 个")

    print("-" * 60)
    print(f"📊 总计将删除 {total_to_delete} 个日志目录")

    if dry_run:
        print("💡 这是预览模式，没有实际删除任何文件")
        print("   使用 --cleanup 选项执行实际删除")
        return

    if total_to_delete == 0:
        print("✅ 没有需要删除的日志目录")
        return

    # 确认删除
    if not force:
        print("\n⚠️  警告: 即将删除以上列出的日志目录！")
        print("   这个操作不可逆，请确认是否继续？")
        response = input("   输入 'yes' 确认删除，或按 Enter 取消: ").strip().lower()

        if response != 'yes':
            print("❌ 操作已取消")
            return

    # 执行删除
    print("\n🗑️  开始删除日志目录...")
    success_count = 0

    for log_dir in delete_list:
        try:
            rel_path = os.path.relpath(log_dir, base_dir)
            print(f"   删除: {rel_path}")
            shutil.rmtree(log_dir)
            success_count += 1
        except Exception as e:
            print(f"   ❌ 删除失败 {log_dir}: {e}")

    print(f"\n✅ 清理完成！成功删除 {success_count}/{total_to_delete} 个日志目录")

    # 显示释放的磁盘空间（粗略计算）
    freed_space = sum(
        sum(f.stat().st_size for f in Path(d).rglob('*') if f.is_file())
        for d in delete_list
    ) / (1024*1024)
    print(f"💾 大约释放了 {freed_space:.1f}MB 磁盘空间")


def start_tensorboard(log_dir, port=6006, host="localhost"):
    """
    启动TensorBoard

    Args:
        log_dir: 日志目录
        port: 端口号
        host: 主机地址
    """
    print(f"🚀 启动TensorBoard...")
    print(f"   日志目录: {log_dir}")
    print(f"   访问地址: http://{host}:{port}")
    print(f"   按 Ctrl+C 停止监控")
    print("-" * 50)

    try:
        # 直接使用Isaac Lab的tensorboard命令，不依赖alias
        python_sh = "/workspace/isaaclab/_isaac_sim/python.sh"
        tensorboard_path = "/workspace/isaaclab/_isaac_sim/tensorboard"

        # 构建tensorboard命令
        tensorboard_cmd = [python_sh, tensorboard_path, "--logdir", str(log_dir), "--port", str(port), "--host", host]

        # 检测是否在Docker环境中
        if os.path.exists('/.dockerenv'):
            # 在Docker容器内，直接执行
            print(f"   🐳 在Docker容器内执行")
            subprocess.run(tensorboard_cmd, check=True)
        else:
            # 在宿主机上，通过docker exec执行
            print(f"   🔗 通过Docker容器执行")
            log_dir_absolute = os.path.abspath(log_dir)
            docker_cmd = [
                "docker", "exec", "-it", "test-isaaclab",
                python_sh, tensorboard_path,
                "--logdir", log_dir_absolute,
                "--port", str(port),
                "--host", host
            ]
            subprocess.run(docker_cmd, check=True)

    except KeyboardInterrupt:
        print("\n👋 TensorBoard监控已停止")
    except FileNotFoundError as e:
        print(f"❌ 未找到TensorBoard相关文件: {e}")
        if os.path.exists('/.dockerenv'):
            print("   在Docker环境中，请检查以下文件是否存在:")
            print(f"   - {python_sh}")
            print(f"   - {tensorboard_path}")
        else:
            print("   请检查:")
            print("   1. Docker是否已安装并运行")
            print("   2. 容器名是否为 'test-isaaclab'")
            print("   3. 容器是否正在运行")
            print("   4. 容器内是否有Isaac Lab环境")
            print("   可以用 'docker ps' 查看运行中的容器")
    except subprocess.CalledProcessError as e:
        print(f"❌ 启动TensorBoard失败: {e}")
        print("\n💡 调试提示:")
        if os.path.exists('/.dockerenv'):
            print("   1. 检查文件是否存在:")
            print(f"      ls -la {python_sh}")
            print(f"      ls -la {tensorboard_path}")
            print("   2. 尝试直接执行:")
            print(f"      {python_sh} {tensorboard_path} --help")
        else:
            print("   1. 检查Docker容器:")
            print("      docker ps | grep test-isaaclab")
            print("   2. 检查容器内文件:")
            print(f"      docker exec test-isaaclab ls -la {python_sh}")
            print(f"      docker exec test-isaaclab ls -la {tensorboard_path}")


def main():
    parser = argparse.ArgumentParser(
        description="TensorBoard监控脚本 - 自动找到最新日志并启动监控",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例用法:
  %(prog)s                          # 使用默认设置监控最新日志
  %(prog)s --list                   # 列出所有可用日志目录
  %(prog)s --logdir logs/2024-01-01  # 监控指定目录
  %(prog)s --port 8080              # 使用指定端口
  %(prog)s --pattern "**/racer/*"   # 使用自定义匹配模式
  %(prog)s --cleanup                # 清理旧日志（保留最新）
  %(prog)s --cleanup --keep 3       # 清理旧日志（保留最新3个）
  %(prog)s --cleanup-dry-run        # 预览将要删除的日志
        """
    )

    parser.add_argument(
        "--logdir",
        type=str,
        help="指定要监控的日志目录路径"
    )

    parser.add_argument(
        "--pattern",
        type=str,
        default="**/drone_pos_ctrl/*",
        help="日志目录匹配模式 (默认: **/drone_pos_ctrl/*)"
    )

    parser.add_argument(
        "--base-dir",
        type=str,
        default="./logs",
        help="日志根目录 (默认: ./logs)"
    )

    parser.add_argument(
        "--port",
        type=int,
        default=6006,
        help="TensorBoard端口号 (默认: 6006)"
    )

    parser.add_argument(
        "--host",
        type=str,
        default="localhost",
        help="TensorBoard主机地址 (默认: localhost)"
    )

    parser.add_argument(
        "--list", "-l",
        action="store_true",
        help="列出所有可用的日志目录"
    )

    # 清理相关选项
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="清理旧日志，保留每组最新的日志目录"
    )

    parser.add_argument(
        "--cleanup-dry-run",
        action="store_true",
        help="预览将要删除的日志目录（不实际删除）"
    )

    parser.add_argument(
        "--keep", "-k",
        type=int,
        default=1,
        help="清理时每组保留的日志数量 (默认: 1)"
    )

    parser.add_argument(
        "--force", "-f",
        action="store_true",
        help="跳过确认提示，强制执行操作"
    )

    args = parser.parse_args()

    # 如果执行清理或预览清理
    if args.cleanup or args.cleanup_dry_run:
        if args.cleanup_dry_run:
            print("🔍 预览模式 - 将要删除的日志目录:")
            cleanup_old_logs(
                args.base_dir,
                args.pattern,
                args.keep,
                dry_run=True,
                force=args.force
            )
        else:
            cleanup_old_logs(
                args.base_dir,
                args.pattern,
                args.keep,
                dry_run=False,
                force=args.force
            )
        return

    # 如果只是列出目录
    if args.list:
        list_all_log_dirs(args.base_dir, args.pattern)
        return

    # 如果指定了日志目录
    if args.logdir:
        log_dir = Path(args.logdir)
        if not log_dir.exists():
            print(f"❌ 指定的日志目录不存在: {log_dir}")
            sys.exit(1)
        print(f"✅ 使用指定的日志目录: {log_dir}")
    else:
        # 自动查找最新日志目录
        log_dir = find_latest_log_dir(args.base_dir, args.pattern)
        if log_dir is None:
            print("❌ 无法找到日志目录，请检查路径或使用 --logdir 指定")
            sys.exit(1)

    # 启动TensorBoard
    start_tensorboard(log_dir, args.port, args.host)


if __name__ == "__main__":
    main()