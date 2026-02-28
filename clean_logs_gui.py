#!/usr/bin/env python3
"""
Log Directory Manager - Interactive TUI for managing training logs.
Supports navigating into directories to browse and delete sub-items.
Usage: python clean_logs_gui.py [--dir LOGS_DIR]
"""

import curses
import os
import re
import shutil
import subprocess
import sys
import argparse
from pathlib import Path
from datetime import datetime


class LogManager:
    def __init__(self, logs_dir: str):
        self.root_dir = Path(logs_dir).resolve()
        self.current_dir = self.root_dir
        self.entries: list[dict] = []
        self.cursor = 0
        self.selected: set[int] = set()
        self.scroll_offset = 0
        self.message = ""
        self.message_color = 0
        self.confirm_mode = False
        self.search_mode = False
        self.search_query = ""
        self.filtered_indices: list[int] = []
        self.refresh_entries()

    @property
    def is_root(self) -> bool:
        return self.current_dir == self.root_dir

    def refresh_entries(self):
        """Scan and load entries (files + directories) in current_dir."""
        self.entries = []
        if not self.current_dir.exists():
            return

        # Sort: directories first, then files, alphabetical within each group
        items = sorted(self.current_dir.iterdir(), key=lambda p: (not p.is_dir(), p.name.lower()))
        for item in items:
            is_dir = item.is_dir()
            size = self._get_size(item)
            try:
                mtime = item.stat().st_mtime
            except OSError:
                mtime = 0.0

            # Check if numbered: NNN_xxx (only relevant at root level)
            match = re.match(r'^(\d{3})_(.+)$', item.name) if is_dir else None

            self.entries.append({
                'path': item,
                'name': item.name,
                'is_dir': is_dir,
                'size': size,
                'size_str': self._human_size(size),
                'numbered': match is not None,
                'num': int(match.group(1)) if match else -1,
                'suffix': match.group(2) if match else item.name,
                'mtime': mtime,
                'mtime_str': datetime.fromtimestamp(mtime).strftime('%m-%d %H:%M') if mtime else '',
            })

        self.selected.clear()
        self.cursor = min(self.cursor, max(0, len(self._visible()) - 1))
        self._update_filter()

    def _get_size(self, path: Path) -> int:
        """Get file or directory size in bytes."""
        try:
            if path.is_file():
                return path.stat().st_size
            result = subprocess.run(
                ['du', '-sb', str(path)], capture_output=True, text=True, timeout=5
            )
            return int(result.stdout.split()[0])
        except Exception:
            return 0

    def _human_size(self, size: int) -> str:
        for unit in ['B', 'K', 'M', 'G', 'T']:
            if size < 1024:
                return f"{size:.1f}{unit}" if unit != 'B' else f"{size}{unit}"
            size /= 1024
        return f"{size:.1f}P"

    def _visible(self) -> list[int]:
        """Return indices of visible (filtered) entries."""
        if self.search_query:
            return self.filtered_indices
        return list(range(len(self.entries)))

    def _update_filter(self):
        if self.search_query:
            q = self.search_query.lower()
            self.filtered_indices = [
                i for i, d in enumerate(self.entries) if q in d['name'].lower()
            ]
        else:
            self.filtered_indices = list(range(len(self.entries)))

    def _navigate_into(self, entry: dict):
        """Enter a subdirectory."""
        if not entry['is_dir']:
            return
        self.current_dir = entry['path']
        self.cursor = 0
        self.scroll_offset = 0
        self.search_query = ""
        self.selected.clear()
        self.refresh_entries()

    def _navigate_up(self):
        """Go up to parent directory (but not above root)."""
        if self.is_root:
            self.message = "Already at root"
            self.message_color = 3
            return
        self.current_dir = self.current_dir.parent
        self.cursor = 0
        self.scroll_offset = 0
        self.search_query = ""
        self.selected.clear()
        self.refresh_entries()

    def delete_selected(self):
        """Delete selected entries. Falls back to sudo on permission errors."""
        visible = self._visible()
        to_delete = [visible[i] for i in self.selected if i < len(visible)]
        deleted = []
        perm_denied: list[dict] = []
        other_errors: list[str] = []

        for idx in sorted(to_delete, reverse=True):
            entry = self.entries[idx]
            try:
                if entry['is_dir']:
                    shutil.rmtree(entry['path'])
                else:
                    entry['path'].unlink()
                deleted.append(entry['name'])
            except PermissionError:
                perm_denied.append(entry)
            except Exception as e:
                other_errors.append(f"{entry['name']}: {e}")

        if perm_denied:
            self._sudo_delete(perm_denied, deleted)
            return

        if other_errors:
            self.message = f"Errors: {'; '.join(other_errors)}"
            self.message_color = 1
        elif deleted:
            self.message = f"Deleted {len(deleted)} item(s)"
            self.message_color = 2

        if self.is_root:
            self._renumber()
        self.refresh_entries()

    def _sudo_delete(self, perm_denied: list[dict], already_deleted: list[str]):
        """Temporarily leave curses to run sudo rm -rf for permission-denied items."""
        stdscr = getattr(self, 'stdscr', None)
        if stdscr is None:
            return

        # Temporarily suspend curses so the terminal is usable for sudo password
        curses.endwin()

        names = [d['name'] for d in perm_denied]
        print(f"\n⚠  Permission denied for {len(perm_denied)} item(s): {', '.join(names)}")
        print("Attempting sudo rm -rf ...\n")

        sudo_ok = []
        sudo_fail = []
        for d in perm_denied:
            try:
                result = subprocess.run(
                    ['sudo', 'rm', '-rf', str(d['path'])],
                    timeout=30,
                )
                if result.returncode == 0:
                    sudo_ok.append(d['name'])
                else:
                    sudo_fail.append(d['name'])
            except subprocess.TimeoutExpired:
                sudo_fail.append(f"{d['name']} (timeout)")
            except Exception as e:
                sudo_fail.append(f"{d['name']} ({e})")

        total_deleted = len(already_deleted) + len(sudo_ok)

        # Resume curses
        stdscr.refresh()
        curses.curs_set(0)

        if sudo_fail:
            self.message = f"Deleted {total_deleted}, failed: {', '.join(sudo_fail)}"
            self.message_color = 1
        else:
            self.message = f"Deleted {total_deleted} item(s) (sudo: {len(sudo_ok)})"
            self.message_color = 2

        if self.is_root:
            self._renumber()
        self.refresh_entries()

    def _renumber(self):
        """Renumber NNN_ prefixed directories sequentially (root level only)."""
        if not self.root_dir.exists():
            return
        dirs = sorted(self.root_dir.iterdir())
        next_num = 1
        renamed = []
        for d in dirs:
            if not d.is_dir():
                continue
            match = re.match(r'^(\d{3})_(.+)$', d.name)
            if match and match.group(2):  # Has number prefix AND non-empty suffix
                old_num = int(match.group(1))
                suffix = match.group(2)
                new_name = f"{next_num:03d}_{suffix}"
                if d.name != new_name:
                    new_path = d.parent / new_name
                    if not new_path.exists():
                        d.rename(new_path)
                        renamed.append((d.name, new_name))
                next_num += 1
        if renamed:
            self.message += f" | Renumbered {len(renamed)} dirs"

    def run(self, stdscr):
        """Main curses loop."""
        self.stdscr = stdscr
        curses.curs_set(0)
        curses.use_default_colors()
        # Init color pairs
        curses.init_pair(1, curses.COLOR_RED, -1)
        curses.init_pair(2, curses.COLOR_GREEN, -1)
        curses.init_pair(3, curses.COLOR_YELLOW, -1)
        curses.init_pair(4, curses.COLOR_CYAN, -1)
        curses.init_pair(5, curses.COLOR_WHITE, curses.COLOR_BLUE)   # selected row
        curses.init_pair(6, curses.COLOR_BLACK, curses.COLOR_CYAN)   # cursor row
        curses.init_pair(7, curses.COLOR_RED, curses.COLOR_WHITE)    # confirm dialog
        curses.init_pair(8, curses.COLOR_WHITE, curses.COLOR_RED)    # delete marker
        curses.init_pair(9, curses.COLOR_BLACK, curses.COLOR_GREEN)  # header
        curses.init_pair(10, curses.COLOR_WHITE, curses.COLOR_MAGENTA)  # cursor + selected

        stdscr.timeout(100)
        stdscr.keypad(True)

        while True:
            self._draw(stdscr)
            key = stdscr.getch()
            if key == -1:
                continue

            if self.confirm_mode:
                self._handle_confirm(key)
                continue

            if self.search_mode:
                self._handle_search(key)
                continue

            self._handle_normal(key)

    def _handle_normal(self, key):
        visible = self._visible()
        n = len(visible)
        if n == 0:
            if key in (ord('q'), ord('Q')):
                if not self.is_root:
                    self._navigate_up()
                else:
                    raise SystemExit(0)
            if key in (27, ord('h'), curses.KEY_LEFT, curses.KEY_BACKSPACE, 127, 8):
                self._navigate_up()
            return

        if key == curses.KEY_UP or key == ord('k'):
            self.cursor = max(0, self.cursor - 1)
        elif key == curses.KEY_DOWN or key == ord('j'):
            self.cursor = min(n - 1, self.cursor + 1)
        elif key == curses.KEY_HOME:
            self.cursor = 0
        elif key == curses.KEY_END:
            self.cursor = n - 1
        elif key == curses.KEY_PPAGE:  # Page Up
            self.cursor = max(0, self.cursor - 10)
        elif key == curses.KEY_NPAGE:  # Page Down
            self.cursor = min(n - 1, self.cursor + 10)
        elif key == ord(' '):  # Toggle select
            if self.cursor in self.selected:
                self.selected.discard(self.cursor)
            else:
                self.selected.add(self.cursor)
            self.cursor = min(n - 1, self.cursor + 1)
        elif key == ord('a') or key == ord('A'):  # Toggle all
            if len(self.selected) == n:
                self.selected.clear()
            else:
                self.selected = set(range(n))
        elif key == ord('l') or key == curses.KEY_RIGHT:  # Enter dir (vim-style)
            if self.cursor < n:
                entry = self.entries[visible[self.cursor]]
                if entry['is_dir']:
                    self._navigate_into(entry)
        elif key == 10:  # Enter
            if self.selected:
                self.confirm_mode = True
            elif self.cursor < n:
                entry = self.entries[visible[self.cursor]]
                if entry['is_dir']:
                    self._navigate_into(entry)
        elif key == ord('d') or key == ord('D'):  # Delete
            if self.selected:
                self.confirm_mode = True
        elif key == ord('h') or key == curses.KEY_LEFT:  # Go up (vim-style)
            self._navigate_up()
        elif key in (curses.KEY_BACKSPACE, 127, 8):  # Backspace = go up
            self._navigate_up()
        elif key == ord('/'):  # Search
            self.search_mode = True
            self.search_query = ""
        elif key == 27:  # Escape
            if self.search_query:
                self.search_query = ""
                self._update_filter()
                self.cursor = 0
                self.selected.clear()
            elif not self.is_root:
                self._navigate_up()
        elif key == ord('r') or key == ord('R'):  # Refresh
            self.refresh_entries()
            self.message = "Refreshed"
            self.message_color = 4
        elif key == ord('q') or key == ord('Q'):
            if not self.is_root:
                self._navigate_up()
            else:
                raise SystemExit(0)

    def _handle_confirm(self, key):
        if key == ord('y') or key == ord('Y'):
            self.delete_selected()
            self.confirm_mode = False
        elif key == ord('n') or key == ord('N') or key == 27:
            self.confirm_mode = False
            self.message = "Cancelled"
            self.message_color = 3

    def _handle_search(self, key):
        if key == 27 or key == 10:  # ESC or Enter
            self.search_mode = False
            if not self.search_query:
                self._update_filter()
        elif key in (curses.KEY_BACKSPACE, 127, 8):
            self.search_query = self.search_query[:-1]
            self._update_filter()
            self.cursor = 0
            self.selected.clear()
        elif 32 <= key <= 126:
            self.search_query += chr(key)
            self._update_filter()
            self.cursor = 0
            self.selected.clear()

    def _draw(self, stdscr):
        stdscr.erase()
        h, w = stdscr.getmaxyx()
        visible = self._visible()
        n = len(visible)

        # ── Header ──
        title = " 📁 Log Directory Manager "
        self._safe_addstr(stdscr, 0, 0, " " * w, curses.color_pair(9) | curses.A_BOLD)
        self._safe_addstr(stdscr, 0, (w - len(title)) // 2, title, curses.color_pair(9) | curses.A_BOLD)

        # Show current path with depth indicator
        try:
            rel = self.current_dir.relative_to(self.root_dir)
            if str(rel) == '.':
                path_display = f" {self.root_dir}"
            else:
                path_display = f" {self.root_dir} / {rel}"
        except ValueError:
            path_display = f" {self.current_dir}"
        self._safe_addstr(stdscr, 1, 0, " " * w, curses.color_pair(9))
        self._safe_addstr(stdscr, 1, 0, path_display[:w], curses.color_pair(9))

        # ── Help bar ──
        if self.is_root:
            help_items = [
                ("↑↓", "move"),
                ("Space", "select"),
                ("a", "all"),
                ("l/→/Enter", "open"),
                ("d/Enter", "delete"),
                ("/", "search"),
                ("r", "refresh"),
                ("q", "quit"),
            ]
        else:
            help_items = [
                ("↑↓", "move"),
                ("Space", "select"),
                ("a", "all"),
                ("l/→/Enter", "open"),
                ("h/←/BS", "back"),
                ("d/Enter", "delete"),
                ("/", "search"),
                ("r", "refresh"),
                ("q", "back"),
            ]
        help_text = "  ".join(f"{k}:{v}" for k, v in help_items)
        self._safe_addstr(stdscr, 2, 0, " " * w, curses.A_DIM)
        self._safe_addstr(stdscr, 2, 1, help_text[:w - 2], curses.A_DIM)

        # ── Column header ──
        row = 3
        hdr = f"  {'':2s} {'':2s} {'Name':<45s} {'Size':>8s}  {'Modified':>12s}"
        self._safe_addstr(stdscr, row, 0, hdr[:w].ljust(w), curses.A_BOLD | curses.A_UNDERLINE)
        row += 1

        # ── List area ──
        list_h = h - row - 3
        if list_h < 1:
            list_h = 1

        # Scroll
        if self.cursor < self.scroll_offset:
            self.scroll_offset = self.cursor
        elif self.cursor >= self.scroll_offset + list_h:
            self.scroll_offset = self.cursor - list_h + 1

        if n == 0:
            empty_msg = "Empty directory" if self.current_dir.exists() else "Directory not found"
            self._safe_addstr(stdscr, row + 1, 3, empty_msg, curses.color_pair(3))
        else:
            for vi in range(self.scroll_offset, min(self.scroll_offset + list_h, n)):
                di = visible[vi]
                d = self.entries[di]
                is_cursor = (vi == self.cursor)
                is_selected = (vi in self.selected)

                # Build marker
                if is_selected:
                    marker = "✗"
                    marker_color = curses.color_pair(1) | curses.A_BOLD
                else:
                    marker = " "
                    marker_color = 0

                # Row style
                if is_cursor and is_selected:
                    row_attr = curses.color_pair(10) | curses.A_BOLD
                elif is_cursor:
                    row_attr = curses.color_pair(6) | curses.A_BOLD
                elif is_selected:
                    row_attr = curses.color_pair(5)
                else:
                    row_attr = 0

                # Pointer
                ptr = "▸" if is_cursor else " "
                icon = "📁" if d['is_dir'] else "📄"

                name = d['name']
                display_name = name + "/" if d['is_dir'] else name
                if len(display_name) > 43:
                    display_name = display_name[:40] + "..."

                line = f" {ptr} {marker} {icon} {display_name:<43s} {d['size_str']:>8s}  {d['mtime_str']:>12s}"
                line = line[:w].ljust(w)

                self._safe_addstr(stdscr, row, 0, line, row_attr)

                # Overwrite marker with red color if selected (unless cursor row overrides)
                if is_selected and not is_cursor:
                    self._safe_addstr(stdscr, row, 3, "✗", marker_color)

                row += 1

        # ── Status bar ──
        status_row = h - 2
        total_size = sum(self.entries[visible[i]]['size'] for i in self.selected if i < n)
        sel_text = (f" {len(self.selected)} selected ({self._human_size(total_size)})"
                    if self.selected else " No selection")

        n_dirs = sum(1 for i in visible if self.entries[i]['is_dir'])
        n_files = len(visible) - n_dirs
        count_text = f"{n_dirs} dirs, {n_files} files"
        if self.search_query:
            count_text += f" (filter: {self.search_query})"
        if not self.is_root:
            count_text = f"[sub] {count_text}"

        self._safe_addstr(stdscr, status_row, 0, " " * w, curses.A_REVERSE)
        self._safe_addstr(stdscr, status_row, 1, sel_text, curses.A_REVERSE | curses.A_BOLD)
        self._safe_addstr(stdscr, status_row, w - len(count_text) - 2, count_text, curses.A_REVERSE)

        # ── Message / Search / Confirm bar ──
        msg_row = h - 1
        if self.confirm_mode:
            n_sel = len(self.selected)
            confirm_text = f"  ⚠  Delete {n_sel} item(s)? [y/N]  "
            self._safe_addstr(stdscr, msg_row, 0, " " * w, curses.color_pair(7))
            self._safe_addstr(stdscr, msg_row, (w - len(confirm_text)) // 2, confirm_text,
                              curses.color_pair(7) | curses.A_BOLD)
        elif self.search_mode:
            search_text = f" Search: {self.search_query}█"
            self._safe_addstr(stdscr, msg_row, 0, " " * w, curses.color_pair(4))
            self._safe_addstr(stdscr, msg_row, 0, search_text[:w], curses.color_pair(4) | curses.A_BOLD)
        elif self.message:
            color = curses.color_pair(self.message_color) if self.message_color else 0
            self._safe_addstr(stdscr, msg_row, 0, f" {self.message}"[:w], color)
            self.message = ""
        else:
            self._safe_addstr(stdscr, msg_row, 0, " " * w, 0)

        # ── Scrollbar ──
        if n > list_h and list_h > 2:
            sb_top = 4
            sb_h = list_h
            thumb_h = max(1, sb_h * list_h // n)
            thumb_pos = sb_top + (sb_h - thumb_h) * self.scroll_offset // max(1, n - list_h)
            for y in range(sb_top, sb_top + sb_h):
                ch = "█" if thumb_pos <= y < thumb_pos + thumb_h else "░"
                self._safe_addstr(stdscr, y, w - 1, ch, curses.color_pair(4))

        stdscr.refresh()

    def _safe_addstr(self, stdscr, y, x, text, attr=0):
        """addstr that won't crash at screen boundaries."""
        h, w = stdscr.getmaxyx()
        if y < 0 or y >= h or x >= w:
            return
        try:
            stdscr.addnstr(y, x, text, w - x, attr)
        except curses.error:
            pass


def main():
    parser = argparse.ArgumentParser(description="Log Directory Manager")
    parser.add_argument(
        '--dir', '-d',
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'logs', 'rsl_rl'),
        help='Path to logs directory'
    )
    args = parser.parse_args()

    if not os.path.isdir(args.dir):
        print(f"Directory not found: {args.dir}")
        sys.exit(1)

    manager = LogManager(args.dir)
    try:
        curses.wrapper(manager.run)
    except (SystemExit, KeyboardInterrupt):
        pass


if __name__ == '__main__':
    main()
