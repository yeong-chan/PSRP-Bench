"""Random PSRP instance generator.

Places blocks on a grid of the given size up to the yard occupancy rate (YOR) and saves instance files (.txt)
and optional preview images (.png).

Usage: python -m psrp.problem_generator
"""
import os
import random
from typing import List, Optional
from collections import deque
from types import SimpleNamespace

from .block import Block
from .problem_loader import save_problem

# pygame is needed only for saving preview images
try:
    os.environ.setdefault('SDL_VIDEODRIVER', 'dummy')
    os.environ.setdefault('PYGAME_HIDE_SUPPORT_PROMPT', '1')   # silence the pygame banner
    import pygame
    PYGAME_AVAILABLE = True
except ImportError:
    PYGAME_AVAILABLE = False


class ProblemGenerator:
    """Generates random yard instances under the given conditions."""
    BLOCK_SIZES = [(1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 3)]
    TARGET_BLOCK_SIZES = [(1, 2), (2, 1), (2, 2), (3, 1), (1, 3), (3, 3)]

    def __init__(self, grid_width: int, grid_height: int,
                 yard_occupancy_rate: float = 0.3, save_images: bool = True,
                 output_root: Optional[str] = None,
                 seed: Optional[int] = None,
                 block_sizes: Optional[List[tuple]] = None,
                 target_sizes: Optional[List[tuple]] = None,
                 accept_fn=None):
        self.grid_width = grid_width
        self.grid_height = grid_height
        self.yard_occupancy_rate = yard_occupancy_rate
        self.save_images = save_images and PYGAME_AVAILABLE

        # with a seed, generation is reproducible regardless of the global random state
        if seed is not None:
            random.seed(seed)
        self.seed = seed
        # alternative size sets; None keeps the class constants
        if block_sizes is not None:
            self.BLOCK_SIZES = list(block_sizes)
        if target_sizes is not None:
            self.TARGET_BLOCK_SIZES = list(target_sizes)
        # accept_fn(blocks) -> (bool, reason). If False the layout is discarded and redrawn
        # (e.g. feasibility at TP 400). None consumes no extra random numbers.
        self.accept_fn = accept_fn
        self.reject_counts = {}
        self.output_root = output_root or (
            f"problems/{grid_width}X{grid_height}/YOR{yard_occupancy_rate}"
        )
        os.makedirs(self.output_root, exist_ok=True)

        self.visualizer = None
        if self.save_images:
            from visualizer.game_visualizer import GameVisualizer
            self.visualizer = GameVisualizer(grid_width, grid_height, "Generator")

    def generate(self, count: int, start_index: int = 1) -> List[str]:
        """Generate `count` instances. Returns the list of instance file paths."""
        print(f"[Generator] Generating {count} problems "
              f"(Size: {self.grid_width}x{self.grid_height}, YOR: {self.yard_occupancy_rate})")

        generated_paths = []
        current_idx = start_index

        for _ in range(count):
            name = f"problem_{current_idx}"
            retry = 0
            while True:
                retry += 1
                blocks = self._create_layout()
                if blocks is None:
                    continue
                if self._is_trivial(blocks):
                    continue
                if self.accept_fn is not None:
                    ok, why = self.accept_fn(blocks)
                    if not ok:
                        self.reject_counts[why] = self.reject_counts.get(why, 0) + 1
                        continue
                break

            path = self._save(name, blocks)
            generated_paths.append(path)
            print(f"  {name} created (retries: {retry}, blocks: {len(blocks)})")
            current_idx += 1

        if self.visualizer:
            self.visualizer.quit()

        print(f"[Generator] Done. Saved to {self.output_root}")
        return generated_paths

    def generate_blocks(self) -> Optional[List[Block]]:
        """Generate one block list without saving a file. Returns None on failure."""
        for _ in range(1000):  # up to 1000 attempts
            blocks = self._create_layout()
            if blocks is not None and not self._is_trivial(blocks):
                return blocks
        return None

    def _create_layout(self) -> Optional[List[Block]]:
        """Place blocks to build a layout; None if the target YOR cannot be reached."""
        grid = set()
        blocks = []

        total_cells = self.grid_width * self.grid_height
        target_area_limit = int(total_cells * self.yard_occupancy_rate)
        current_area = 0

        # 1. target block
        tw, th = random.choice(self.TARGET_BLOCK_SIZES)
        tx = random.randint(0, self.grid_width // 2)
        ty = random.randint(0, self.grid_height - th)

        target = Block(tx, ty, tw, th, is_target=True, weight=1.0)
        blocks.append(target)
        for r in range(ty, ty + th):
            for c in range(tx, tx + tw):
                grid.add((c, r))
        current_area += tw * th

        # 2. obstacle blocks
        max_failures = 500
        failures = 0

        while current_area < target_area_limit:
            if failures >= max_failures:
                return None

            remaining = target_area_limit - current_area
            if remaining < 2:
                break

            if remaining == 2:
                candidate_sizes = [(1, 2), (2, 1)]
            elif remaining == 3:
                candidate_sizes = [(1, 3), (3, 1)]
            else:
                candidate_sizes = [
                    (w, h) for w, h in self.BLOCK_SIZES if (w * h) <= remaining
                ]

            if not candidate_sizes:
                break

            bw, bh = random.choice(candidate_sizes)
            px = random.randint(0, self.grid_width - bw)
            py = random.randint(0, self.grid_height - bh)

            collision = False
            for r in range(py, py + bh):
                for c in range(px, px + bw):
                    if (c, r) in grid:
                        collision = True
                        break
                if collision:
                    break

            if not collision:
                block_area = bw * bh
                w_val = block_area * random.uniform(50, 100)
                new_block = Block(px, py, bw, bh, weight=w_val)
                blocks.append(new_block)
                for r in range(py, py + bh):
                    for c in range(px, px + bw):
                        grid.add((c, r))
                current_area += block_area
                failures = 0
            else:
                failures += 1

        return blocks

    def _is_trivial(self, blocks: List[Block]) -> bool:
        """True if the target alone can reach the exit by BFS (too easy, discarded)."""
        target = blocks[0]

        obstacles = set()
        for b in blocks[1:]:
            for r in range(b.y, b.y + b.h):
                for c in range(b.x, b.x + b.w):
                    obstacles.add((c, r))

        queue = deque([(target.x, target.y)])
        visited = {(target.x, target.y)}

        while queue:
            cx, cy = queue.popleft()
            if cx + target.w == self.grid_width:
                return True

            for dx, dy in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx and nx + target.w <= self.grid_width and
                        0 <= ny and ny + target.h <= self.grid_height):
                    continue

                is_blocked = False
                for r in range(ny, ny + target.h):
                    for c in range(nx, nx + target.w):
                        if (c, r) in obstacles:
                            is_blocked = True
                            break
                    if is_blocked:
                        break

                if not is_blocked and (nx, ny) not in visited:
                    visited.add((nx, ny))
                    queue.append((nx, ny))

        return False

    def _save(self, name: str, blocks: List[Block]) -> str:
        """Save the instance file (.txt) and preview image (.png)."""
        problem_folder = os.path.join(self.output_root, name)
        os.makedirs(problem_folder, exist_ok=True)

        txt_path = os.path.join(problem_folder, f"{name}.txt")
        save_problem(txt_path, self.grid_width, self.grid_height, blocks)

        if self.save_images and self.visualizer:
            png_path = os.path.join(problem_folder, f"{name}.png")
            self._render_and_save(blocks, png_path)

        return txt_path

    def _render_and_save(self, blocks: List[Block], filepath: str):
        """Render the layout to an image file."""
        from visualizer.game_visualizer import COLORS, draw_block

        surface = self.visualizer.screen
        surface.fill(COLORS['BG'])
        self.visualizer._draw_grid_lines()

        for i, b in enumerate(blocks):
            draw_block(surface, b, self.visualizer.CELL_SIZE,
                       highlight=False, weight_limit=None)

        pygame.image.save(surface, filepath)


if __name__ == "__main__":
    NUM_PROBLEMS = 100
    SEED = 42
    random.seed(SEED)

    for yor in [0.3, 0.5, 0.7]:
        for gw, gh in [(10, 10), (15, 10), (20, 10)]:
            gen = ProblemGenerator(gw, gh, yor, save_images=PYGAME_AVAILABLE)
            gen.generate(NUM_PROBLEMS)
