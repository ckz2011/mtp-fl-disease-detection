import matplotlib.pyplot as plt
import numpy as np

# Data
variants = ['Variant 1', 'Variant 2', 'Variant 3', 'Variant 4', 'Variant 5', 'Variant 6']
average_precision = [1.00, 0.88, 0.50, 0.60, 0.86, 0.66]
average_recall = [0.85, 0.88, 0.78, 0.77, 0.75, 0.73]
average_f1_score = [0.92, 0.88, 0.61, 0.67, 0.80, 0.69]
num_images = [5216, 16, 561, 662, 164, 622]

# Set up the figure and axis
fig, ax = plt.subplots(figsize=(10, 6))

# Plot Average Precision, Recall, and F1 Score
width = 0.2
x = np.arange(len(variants))  # Position of variants on the x-axis

bar1 = ax.bar(x - width, average_precision, width, label='Average Precision')
bar2 = ax.bar(x, average_recall, width, label='Average Recall')
bar3 = ax.bar(x + width, average_f1_score, width, label='Average F1 Score')

# Adding titles and labels
ax.set_title('Performance Metrics by Variant')
ax.set_xlabel('Variants')
ax.set_ylabel('Scores')
ax.set_xticks(x)
ax.set_xticklabels(variants)
ax.legend()

# Adding annotations for the number of images and bar labels
for i, num in enumerate(num_images):
    ax.text(x[i], -0.05, f'{num} images', ha='center', va='bottom', fontsize=9, color='black')

# Adding bar labels for each metric
for i, bar in enumerate(bar1):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, 
            f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=10)

for i, bar in enumerate(bar2):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, 
            f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=10)

for i, bar in enumerate(bar3):
    ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01, 
            f'{bar.get_height():.2f}', ha='center', va='bottom', fontsize=10)

# Save the chart as a PNG file
plt.tight_layout()
plt.savefig('performance_metrics_by_variant.png')

# Display the chart
plt.show()
