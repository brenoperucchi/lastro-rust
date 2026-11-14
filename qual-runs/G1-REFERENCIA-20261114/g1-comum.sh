# Funcoes comuns dos roteiros do G-1. Uso: source g1-comum.sh
exige() { for v in "$@"; do [ -n "${!v:-}" ] || { echo "falta a variavel $v (ver env-exemplo.sh)" >&2; exit 2; }; done; }
