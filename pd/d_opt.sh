#!/bin/bash
D=$(cd "$(dirname "$0")" && pwd)
exec "$D/d.sh" "$@"
