#!/bin/bash
D=$(cd "$(dirname "$0")" && pwd)
exec "$D/p.sh" "$@"
