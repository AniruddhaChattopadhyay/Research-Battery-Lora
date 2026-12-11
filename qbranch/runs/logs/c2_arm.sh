#!/bin/zsh
# C2 checks of one history arm on news: own facts, then the facts of a zero-knowledge build.
# Usage: c2_arm.sh <variant> <build dir> <tag prefix> <zero-knowledge variant or dir suffix>
cd /Users/aniruddha/Documents/research/qbranch
V=$1; B=$2; T=$3; Z=$4; R=${5:-runs/multihoprag_nall}
uv run python analysis/c2_v2.py $R --variant $V --build $B --n 4000 --tag ${T}h --fit_only --shared_control $Z --mem_n 0 > runs/logs/c2_${B}_own.log 2>&1
uv run python analysis/c2_v2.py $R --variant $V --build $B --n 4000 --tag ${T}h_basefacts --facts_from $Z --fit_only --mem_n 0 > runs/logs/c2_${B}_basefacts.log 2>&1
echo C2_DONE $B
