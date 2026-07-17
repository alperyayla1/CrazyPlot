import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import os


class LDLErrorGridZoneMap:
    def __init__(self, output_dir):
        """
        Initialize the Error Grid Zone Map class for creating explanation figure.
        """
        self.output_dir = output_dir

        # Error grid parameters
        self.low_ldl_cutpoint = 70
        self.high_ldl_cutpoint = 190
        self.allowed_error_percent = 12
        self.max_val = 350  # Fixed axis limit for zone map

        # Create output directory
        os.makedirs(output_dir, exist_ok=True)

    def create_zone_map_explanation(self):
        """Create a clean zone map explanation figure."""

        # Create figure
        plt.figure(figsize=(10, 8))
        ax = plt.gca()

        # Draw reference lines
        ax.plot([0, self.max_val], [0, self.max_val], 'k--', alpha=0.8, linewidth=2, label='Identity line')
        ax.plot([0, self.max_val], [0, self.max_val * (1 + self.allowed_error_percent / 100)], 'k-', alpha=0.6,
                linewidth=1.5)
        ax.plot([0, self.max_val], [0, self.max_val * (1 - self.allowed_error_percent / 100)], 'k-', alpha=0.6,
                linewidth=1.5)

        # Draw cutpoint lines
        ax.axhline(y=self.low_ldl_cutpoint, color='r', linestyle='--', alpha=0.8, linewidth=2)
        ax.axhline(y=self.high_ldl_cutpoint, color='r', linestyle='--', alpha=0.8, linewidth=2)
        ax.axvline(x=self.low_ldl_cutpoint, color='r', linestyle='--', alpha=0.8, linewidth=2)
        ax.axvline(x=self.high_ldl_cutpoint, color='r', linestyle='--', alpha=0.8, linewidth=2)

        # Color zones with higher alpha for better visibility
        zones = [
            ((self.high_ldl_cutpoint, 0), (self.max_val - self.high_ldl_cutpoint, self.high_ldl_cutpoint), 'pink'),
            ((0, self.high_ldl_cutpoint), (self.high_ldl_cutpoint, self.max_val - self.high_ldl_cutpoint), 'tan'),
            ((self.low_ldl_cutpoint, 0), (self.high_ldl_cutpoint - self.low_ldl_cutpoint, self.low_ldl_cutpoint),
             'gold'),
            ((0, self.low_ldl_cutpoint), (self.low_ldl_cutpoint, self.high_ldl_cutpoint - self.low_ldl_cutpoint),
             'lightblue')
        ]

        for (x, y), (width, height), color in zones:
            ax.add_patch(patches.Rectangle((x, y), width, height, alpha=0.4, color=color))

        # Add zone labels
        # Zone A (lower left, within error limits, below identity line)
        ax.text(35, 35, 'Zone A\nAcceptable\nAnalytical\nAccuracy',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Zone B (upper left, within error limits, above identity line)
        ax.text(35, 100, 'Zone B\nAcceptable\nAnalytical\nAccuracy',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Zone C (lower middle, outside error limits, below identity line)
        ax.text(130, 100, 'Zone C\nAnalytical\nInaccuracy',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Zone D (upper middle, outside error limits, above identity line)
        ax.text(130, 200, 'Zone D\nAnalytical\nInaccuracy',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Zone E (lower right, clinical error zone)
        ax.text(270, 35, 'Zone E\nClinical\nError\nZone',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Zone F (upper right, clinical error zone)
        ax.text(35, 270, 'Zone F\nClinical\nError\nZone',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Zone G (lower left corner, clinical error zone)
        ax.text(130, 35, 'Zone G\nClinical\nError\nZone',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Zone H (upper left corner, clinical error zone)
        ax.text(35, 130, 'Zone H\nClinical\nError\nZone',
                ha='center', va='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='white', alpha=0.8))

        # Set consistent tick spacing
        tick_spacing = 50
        x_ticks = np.arange(0, self.max_val + tick_spacing, tick_spacing)
        y_ticks = np.arange(0, self.max_val + tick_spacing, tick_spacing)

        ax.set_xticks(x_ticks)
        ax.set_yticks(y_ticks)

        # Labels and formatting
        ax.set_xlabel('Measured LDL-C (mg/dL)', fontsize=12, fontweight='bold')
        ax.set_ylabel('Predicted LDL-C (mg/dL)', fontsize=12, fontweight='bold')
        ax.set_xlim(0, self.max_val)
        ax.set_ylim(0, self.max_val)

        # Add grid
        ax.grid(True, alpha=0.3)

        # Add legend for lines
        ax.text(250, 320, '±12% Error Limits', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightgray', alpha=0.8))

        ax.text(250, 300, 'Clinical Cutpoints:\n70 & 190 mg/dL', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.3', facecolor='lightcoral', alpha=0.8))

        # Adjust layout
        plt.tight_layout()

        # Save plot
        output_path_jpg = os.path.join(self.output_dir, 'LDL_Error_Grid_Zone_Map.jpg')
        output_path_pdf = os.path.join(self.output_dir, 'LDL_Error_Grid_Zone_Map.pdf')

        plt.savefig(output_path_jpg, dpi=300, format='jpeg', bbox_inches='tight', facecolor='white')
        plt.savefig(output_path_pdf, format='pdf', bbox_inches='tight', facecolor='white')

        # Show the plot
        plt.show()

        print(f"Error grid zone map saved to:")
        print(f"  {output_path_jpg}")
        print(f"  {output_path_pdf}")


def main():
    """Main function to create the Error Grid Zone Map."""
    # Set output directory
    output_dir = "C:/Users/alper/OneDrive/Masaüstü/BetaQuantification"

    # Create zone map instance
    zone_map = LDLErrorGridZoneMap(output_dir)

    # Generate zone map explanation
    zone_map.create_zone_map_explanation()

    print("\nError Grid Zone Map explanation completed!")


if __name__ == "__main__":
    main()