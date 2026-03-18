#!/bin/bash
# Monitor JEPA training progress

LOG_FILE="training_results/training_log.txt"

echo "========================================"
echo "JEPA Training Monitor"
echo "========================================"
echo ""

if [ ! -f "$LOG_FILE" ]; then
    echo "❌ Log file not found: $LOG_FILE"
    exit 1
fi

# Check if training process is running
if pgrep -f "train_jepa_parallel.py" > /dev/null; then
    echo "✓ Training process is RUNNING"
else
    echo "⚠ Training process is NOT running"
fi

echo ""
echo "--- Latest Progress ---"
echo ""

# Show last 40 lines of log
tail -40 "$LOG_FILE"

echo ""
echo "========================================"
echo "Quick Stats:"
echo "========================================"

# Count completed configs
completed=$(grep -c "✓ Completed in" "$LOG_FILE")
echo "Completed configs: $completed / 13"

# Show system resources
echo ""
echo "System Resources:"
top -l 1 | grep "CPU usage" | head -1
top -l 1 | grep "PhysMem" | head -1

echo ""
echo "To watch live: tail -f $LOG_FILE"
echo "To stop training: pkill -f train_jepa_parallel.py"
