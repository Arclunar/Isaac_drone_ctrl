#!/bin/bash
# ============================================================================
# Interactive log directory cleaner
# ============================================================================
# Use arrow keys to navigate, Space to select/deselect, Enter to delete.

LOGS_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/logs/rsl_rl"

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
CYAN='\033[0;36m'
BOLD='\033[1m'
DIM='\033[2m'
REVERSE='\033[7m'
NC='\033[0m'

if [ ! -d "$LOGS_DIR" ]; then
    echo -e "${RED}Directory not found: ${LOGS_DIR}${NC}"
    exit 1
fi

# Get list of directories
mapfile -t dirs < <(find "$LOGS_DIR" -mindepth 1 -maxdepth 1 -type d | sort)

if [ ${#dirs[@]} -eq 0 ]; then
    echo -e "${YELLOW}No directories found in ${LOGS_DIR}${NC}"
    exit 0
fi

# Get directory sizes
declare -a sizes
for d in "${dirs[@]}"; do
    sizes+=("$(du -sh "$d" 2>/dev/null | cut -f1)")
done

# State
cursor=0
declare -A selected

draw() {
    local buf=""

    buf+="${BOLD}${CYAN}╔══════════════════════════════════════════════════════════════╗${NC}\n"
    buf+="${BOLD}${CYAN}║${NC}  ${BOLD}Log Directory Cleaner${NC}  ${DIM}(${LOGS_DIR})${NC}\n"
    buf+="${BOLD}${CYAN}╠══════════════════════════════════════════════════════════════╣${NC}\n"
    buf+="${BOLD}${CYAN}║${NC}  ${DIM}↑/↓: Navigate  Space: Select  Enter: Delete  a: All  q: Quit${NC}\n"
    buf+="${BOLD}${CYAN}╚══════════════════════════════════════════════════════════════╝${NC}\n"
    buf+="\n"

    local sel_count=0
    for i in "${!dirs[@]}"; do
        local name
        name=$(basename "${dirs[$i]}")
        local size="${sizes[$i]}"
        local prefix="  "
        local marker="  "
        local line_style=""

        if [[ -n "${selected[$i]}" ]]; then
            marker="${RED}✗ ${NC}"
            ((sel_count++))
        else
            marker="  "
        fi

        if [ "$i" -eq "$cursor" ]; then
            prefix="${CYAN}▸ ${NC}"
            line_style="${REVERSE}"
        else
            prefix="  "
        fi

        buf+="$(printf "  %b%b%b %-45s %6s%b" "$prefix" "$marker" "$line_style" "$name" "$size" "${NC}")\n"
    done

    buf+="\n"
    if [ "$sel_count" -gt 0 ]; then
        buf+="  ${YELLOW}${sel_count} selected${NC} — press ${BOLD}Enter${NC} to delete          \n"
    else
        buf+="  ${DIM}No directories selected${NC}                          \n"
    fi

    # Single write: move to top and output everything at once
    printf "\033[H%b" "$buf"
}

cleanup() {
    tput cnorm  # show cursor
    tput rmcup  # restore screen
    exit 0
}
trap cleanup EXIT INT TERM

# Init screen
tput smcup  # save screen
tput civis  # hide cursor
draw

while true; do
    # Read single key
    IFS= read -rsn1 key

    case "$key" in
        $'\x1b')  # Escape sequence
            read -rsn2 -t 0.01 rest
            case "$rest" in
                '[A')  # Up
                    ((cursor > 0)) && ((cursor--))
                    ;;
                '[B')  # Down
                    ((cursor < ${#dirs[@]} - 1)) && ((cursor++))
                    ;;
            esac
            ;;
        ' ')  # Space - toggle selection
            if [[ -n "${selected[$cursor]}" ]]; then
                unset "selected[$cursor]"
            else
                selected[$cursor]=1
            fi
            ;;
        'a'|'A')  # Select/deselect all
            if [ ${#selected[@]} -eq ${#dirs[@]} ]; then
                selected=()
            else
                for i in "${!dirs[@]}"; do
                    selected[$i]=1
                done
            fi
            ;;
        '')  # Enter - delete selected
            if [ ${#selected[@]} -eq 0 ]; then
                continue
            fi

            # Confirmation
            tput cnorm
            echo ""
            echo -e "  ${RED}${BOLD}Delete ${#selected[@]} directories? [y/N]${NC} "
            read -rsn1 confirm
            if [[ "$confirm" =~ ^[Yy]$ ]]; then
                for i in "${!selected[@]}"; do
                    rm -rf "${dirs[$i]}"
                    echo -e "  ${RED}Deleted:${NC} $(basename "${dirs[$i]}")"
                done

                # Renumber: collect all numbered dirs, sort, reassign sequential numbers
                echo ""
                echo -e "  ${CYAN}Renumbering directories...${NC}"
                mapfile -t remaining < <(find "$LOGS_DIR" -mindepth 1 -maxdepth 1 -type d -printf '%f\n' | sort)
                next_num=1
                for dname in "${remaining[@]}"; do
                    # Only process dirs starting with NNN_ pattern (3-digit number + underscore + non-empty suffix)
                    if [[ "$dname" =~ ^([0-9]{3})_(.+)$ ]]; then
                        old_num="${BASH_REMATCH[1]}"
                        suffix="${BASH_REMATCH[2]}"
                        # Safety: skip if suffix is empty
                        if [ -z "$suffix" ]; then
                            continue
                        fi
                        new_num=$(printf "%03d" "$next_num")
                        if [ "$old_num" != "$new_num" ]; then
                            # Double check source exists and target doesn't
                            if [ -d "${LOGS_DIR}/${dname}" ] && [ ! -e "${LOGS_DIR}/${new_num}_${suffix}" ]; then
                                mv "${LOGS_DIR}/${dname}" "${LOGS_DIR}/${new_num}_${suffix}"
                                echo -e "  ${DIM}${old_num}_${suffix} → ${new_num}_${suffix}${NC}"
                            fi
                        fi
                        ((next_num++))
                    fi
                done

                echo ""
                echo -e "  ${GREEN}Done! Press any key to continue...${NC}"
                read -rsn1
                # Refresh directory list
                mapfile -t dirs < <(find "$LOGS_DIR" -mindepth 1 -maxdepth 1 -type d | sort)
                sizes=()
                for d in "${dirs[@]}"; do
                    sizes+=("$(du -sh "$d" 2>/dev/null | cut -f1)")
                done
                selected=()
                cursor=0
                if [ ${#dirs[@]} -eq 0 ]; then
                    tput cup 0 0; tput ed
                    echo -e "${GREEN}All directories cleaned!${NC}"
                    sleep 1
                    exit 0
                fi
                # Clear screen for fresh redraw after renumber
                tput cup 0 0; tput ed
            fi
            tput civis
            ;;
        'q'|'Q')
            exit 0
            ;;
    esac

    draw
done
