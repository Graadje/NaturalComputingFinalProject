import pygame
import random
import math
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Render to buffer only to prevent interactive windows from stalling the background thread
import matplotlib.pyplot as plt
import matplotlib.figure
import matplotlib.backends.backend_agg
import threading
import queue
import tkinter as tk
from PIL import Image, ImageTk

WIDTH, HEIGHT = 800, 600
FPS = 60

BG_COLOR = (30, 30, 30)
APPLE_COLOR = (220, 50, 50)
TREE_COLOR = (34, 139, 34)  

COLOR_MAP = {'implicit': (135, 206, 250), 'explicit': (255, 190, 100)}
PLOT_COLOR_MAP = {'implicit': '#1f77b4', 'explicit': '#ff7f0e'}

ENERGY_MAX = 200
ENERGY_FROM_APPLE = 40
SPEED_COST_MULTIPLIER = 0.05  

ACTION_NAMES = ['food', 'random', 'rest', 'toward_blobs', 'away_blobs']


class GeneticHistory:
    def __init__(self):
        self.days = []
        self.active_species_history = []

    def record(self, day, blobs):
        self.days.append(day)
        self.active_species_history.append(self._snapshot(blobs))

    @staticmethod
    def _snapshot(blobs):
        if not blobs: 
            return None
        speeds = np.array([b.speed for b in blobs])
        thresholds = np.array([b.appetite_threshold for b in blobs])
        action_matrix = np.array([b.action_probs for b in blobs])
        
       
        scores = []
        for b in blobs:
            
            spent = b.energy_spent_today if b.energy_spent_today > 0 else 1.0
            scores.append((b.apples_eaten_today * 3) / spent)
        mean_fitness = np.mean(scores) if scores else 0.0
        # ---------------------------------------------------------

        mean = {'speed': speeds.mean(),
                'appetite_threshold': thresholds.mean(),
                'fitness': mean_fitness,
                'population': len(blobs)}
        var  = {'speed': speeds.var(),
                'appetite_threshold': thresholds.var()}
        for i, a in enumerate(ACTION_NAMES):
            mean[f'p_{a}'] = action_matrix[:, i].mean()
            var[f'p_{a}']  = action_matrix[:, i].var()
        return {'mean': mean, 'var': var}
PLOT_W, PLOT_H = 1300, 700  

class LivePlot:
    ATTRS = [
        ('speed',              'Speed'),
        ('appetite_threshold', 'Appetite Threshold'),
        ('p_food',             'P(Food)'),
        ('p_random',           'P(Random)'),
        ('p_rest',             'P(Rest)'),
        ('p_toward_blobs',     'P(Toward Blobs)'),
        ('p_away_blobs',       'P(Away Blobs)')
    ]

    LAYOUT_MAP = {
        'speed': (1, 0),
        'appetite_threshold': (1, 2),
        'p_food': (2, 0),
        'p_random': (2, 2),
        'p_rest': (3, 0),
        'p_toward_blobs': (3, 2),
        'p_away_blobs': (4, 0)
    }

    def __init__(self, species_name):
        self.species_name = species_name
        self._queue = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._tk_loop, daemon=True)
        self._thread.start()

    def _tk_loop(self):
        self._root = tk.Tk()
        self._root.title(f"Evolution Tracking Dashboard - {self.species_name.upper()}")
        self._root.configure(bg='white')
        self._label = tk.Label(self._root, bg='white')
        self._label.pack()
        self._poll()
        self._root.mainloop()

    def _poll(self):
        try:
            img = self._queue.get_nowait()
            tk_img = ImageTk.PhotoImage(img)
            self._label.configure(image=tk_img)
            self._label.image = tk_img
            self._root.geometry(f"{img.width}x{img.height}")
        except queue.Empty:
            pass
        self._root.after(100, self._poll)

    @staticmethod
    def extract_mean(series, key):
        return [snap['mean'].get(key, np.nan) if snap else np.nan for snap in series]

    @staticmethod
    def extract_var(series, key):
        return [snap['var'].get(key, np.nan) if snap else np.nan for snap in series]

    def _generate_figure(self, history: 'GeneticHistory'):
        days = history.days
        dpi = 100
        fig = matplotlib.figure.Figure(figsize=(PLOT_W / dpi, PLOT_H / dpi), dpi=dpi)
        fig.patch.set_facecolor('white')

        import matplotlib.gridspec as gridspec
        gs = gridspec.GridSpec(5, 4, figure=fig, hspace=0.6, wspace=0.35, left=0.06, right=0.96, top=0.90, bottom=0.08)
        fig.suptitle(f'Genetic Evolution Dashboard: Species {self.species_name.upper()}', color='black', fontsize=14, fontweight='bold')

        def style_ax(ax, title, ylabel, is_bottom=False):
            ax.set_facecolor('#fdfdfd')
            ax.set_title(title, fontsize=10, fontweight='bold')
            ax.set_ylabel(ylabel, fontsize=9)
            for spine in ax.spines.values():
                spine.set_edgecolor('#555555')
            ax.tick_params(colors='black', labelsize=8)
            if is_bottom:
                ax.set_xlabel("Day", fontsize=9)

        ax_pop = fig.add_subplot(gs[0, :])
        style_ax(ax_pop, 'Population Size Dynamics', 'N Count')
        ax_pop.plot(days, self.extract_mean(history.active_species_history, 'population'), color=PLOT_COLOR_MAP[self.species_name], linewidth=2.0, label=f'{self.species_name.capitalize()}')
        ax_pop.legend(fontsize=8, loc='upper left')

        for key, label in self.ATTRS:
            r, c = self.LAYOUT_MAP[key]
            is_last = (r == 4 or (r == 3 and c == 2))

            ax_mean = fig.add_subplot(gs[r, c])
            style_ax(ax_mean, f'{label} Mean', '', is_bottom=is_last)
            ax_mean.plot(days, self.extract_mean(history.active_species_history, key), color=PLOT_COLOR_MAP[self.species_name], linewidth=1.5)

            ax_var = fig.add_subplot(gs[r, c + 1])
            style_ax(ax_var, f'{label} Variance', '', is_bottom=is_last)
            ax_var.plot(days, self.extract_var(history.active_species_history, key), color=PLOT_COLOR_MAP[self.species_name], linewidth=1.5)

        return fig

    def update(self, history: 'GeneticHistory'):
        if not history.days:
            return
        fig = self._generate_figure(history)
        canvas = matplotlib.backends.backend_agg.FigureCanvasAgg(fig)
        canvas.draw()
        buf = canvas.buffer_rgba()
        w, h = canvas.get_width_height()
        arr = np.frombuffer(buf, dtype=np.uint8).reshape(h, w, 4)
        img = Image.fromarray(arr, 'RGBA')
        try:
            self._queue.get_nowait()
        except queue.Empty:
            pass
        self._queue.put(img)
        plt.close(fig)

    def save_to_disk(self, history: 'GeneticHistory', filename="evolution_at_interrupt.png"):
        if not history.days:
            return
        fig = self._generate_figure(history)
        fig.savefig(filename, dpi=150, bbox_inches='tight')
        plt.close(fig)


class AppleTree:
    def __init__(self, x, y, apples_to_spawn, ticks_per_window):
        self.x = x
        self.y = y
        self.radius = 10
        self.spawn_ticks = sorted([random.randint(0, max(1, ticks_per_window - 1)) for _ in range(apples_to_spawn)])

    def draw(self, surface):
        pygame.draw.circle(surface, TREE_COLOR, (int(self.x), int(self.y)), self.radius, 2)


class Apple:
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.radius = 4

    def draw(self, surface):
        pygame.draw.circle(surface, APPLE_COLOR, (int(self.x), int(self.y)), self.radius)


class Blob:
    def __init__(self, x, y, species, sight_food, sight_blob, genome=None):
        self.x, self.y = x, y
        self.species = species  
        self.radius = 8
        self.energy = ENERGY_MAX
        self.apples_eaten_today = 0
        self.energy_spent_today = 0
        self.sight_food = sight_food
        self.sight_blob = sight_blob

        if genome:
            self.action_probs = genome['action_probs']
            self.speed = genome['speed']
            self.appetite_threshold = genome['appetite_threshold']
        else:
            self.action_probs = np.ones(5) / 5.0
            self.speed = random.uniform(1.0, 3.0)
            self.appetite_threshold = random.uniform(50, 150)

        self.heading = random.uniform(0, 2 * math.pi)

    def choose_action(self):
        return np.random.choice(ACTION_NAMES, p=self.action_probs)

    def move(self, action, apples, blobs, base_cost):
        if self.energy <= 0: return

        if self.energy > self.appetite_threshold or not apples:
            self.energy -= base_cost
            self.energy_spent_today += base_cost
            return

        dx, dy = 0, 0
        moving = True

        def execute_action(act):
            nonlocal dx, dy, moving
            if act == 'rest': moving = False
            elif act == 'random':
                self.heading += random.gauss(0, 0.2)
                dx = math.cos(self.heading) * self.speed
                dy = math.sin(self.heading) * self.speed
            elif act in ['toward_blobs', 'away_blobs']:
                visible = [b for b in blobs if b is not self and b.energy > 0 and math.hypot(b.x - self.x, b.y - self.y) <= self.sight_blob]
                if visible:
                    nearest = min(visible, key=lambda b: math.hypot(b.x - self.x, b.y - self.y))
                    self.heading = math.atan2(nearest.y - self.y, nearest.x - self.x) if act == 'toward_blobs' else math.atan2(self.y - nearest.y, self.x - nearest.x)
                    dx, dy = math.cos(self.heading) * self.speed, math.sin(self.heading) * self.speed
                else: moving = False

        if action == 'rest': moving = False
        elif action in ['random', 'toward_blobs', 'away_blobs']: execute_action(action)
        elif action == 'food':
            visible_apples = [a for a in apples if math.hypot(a.x - self.x, a.y - self.y) <= self.sight_food]
            if visible_apples:
                nearest = min(visible_apples, key=lambda a: math.hypot(a.x - self.x, a.y - self.y))
                self.heading = math.atan2(nearest.y - self.y, nearest.x - self.x)
                dx, dy = math.cos(self.heading) * self.speed, math.sin(self.heading) * self.speed
            else:
                fallback_actions = ACTION_NAMES[1:]
                fallback_probs = self.action_probs[1:]
                probs_sum = fallback_probs.sum()
                normalized_probs = fallback_probs / probs_sum if probs_sum > 0 else np.ones(4)/4.0
                execute_action(np.random.choice(fallback_actions, p=normalized_probs))

        if moving:
            new_x, new_y = self.x + dx, self.y + dy
            if new_x <= self.radius or new_x >= WIDTH - self.radius: self.heading = math.pi - self.heading  
            if new_y <= self.radius or new_y >= HEIGHT - self.radius: self.heading = -self.heading            
            self.x = max(self.radius, min(WIDTH - self.radius, new_x))
            self.y = max(self.radius, min(HEIGHT - self.radius, new_y))
            cost = base_cost + (self.speed ** 2 * SPEED_COST_MULTIPLIER)
        else: cost = base_cost

        self.energy -= cost
        self.energy_spent_today += cost

    def draw(self, surface):
        color = (80, 80, 80) if self.energy <= 0 else COLOR_MAP[self.species]
        if self.energy > 0: 
            pygame.draw.circle(surface, color, (int(self.x), int(self.y)), int(self.sight_blob), 1)
            pygame.draw.circle(surface, (100, 100, 100), (int(self.x), int(self.y)), int(self.sight_food), 1)
            
        pygame.draw.circle(surface, color, (int(self.x), int(self.y)), self.radius)
        if self.energy > 0:
            pygame.draw.rect(surface, (0, 255, 0), (self.x - 7.5, self.y - 12, 15 * (self.energy / ENERGY_MAX), 3))


class Simulation:
    def __init__(self, params, seed=42, headless=False):
        self.headless = headless
        self.seed = seed
        
        self.species = params['species']
        self.day_length_ticks = params['day_length_ticks']
        self.daily_apple_count = params['daily_apple_count']
        self.starting_blobs = params['starting_blobs']
        self.num_trees = params['num_trees']
        self.sight_food = params['sight_food']
        self.sight_blob = params['sight_blob']
        self.selection_pressure_pct = params.get('selection_pressure_pct', 50)
        
        self.apples_per_tree = max(1, self.daily_apple_count // self.num_trees)
        self.ticks_per_tree_window = max(1, self.day_length_ticks // self.num_trees)
        self.base_tick_cost = (ENERGY_MAX / self.day_length_ticks) * 1.01

        random.seed(self.seed)
        np.random.seed(self.seed)

        if not self.headless:
            pygame.init()
            self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
            pygame.display.set_caption(f"Sensory Realtime Run")
            self.clock = pygame.time.Clock()
            self.font = pygame.font.SysFont("Arial", 18)
            self.live_plot = LivePlot(self.species)
        else:
            self.live_plot = None
            self.clock = pygame.time.Clock() 

        self.day = 1
        self.tick = 0
        self.apples = []
        self.trees = []      
        self.blobs = []
        self.history = GeneticHistory()
        self.setup_initial_state()

    def generate_daily_trees(self):
        self.trees = []
        for _ in range(self.num_trees):
            tx = random.uniform(50, WIDTH - 50)
            ty = random.uniform(50, HEIGHT - 50)
            self.trees.append(AppleTree(tx, ty, self.apples_per_tree, self.ticks_per_tree_window))
        random.shuffle(self.trees)

    @staticmethod
    def random_scattered_position():
        margin = 15
        return random.uniform(margin, WIDTH - margin), random.uniform(margin, HEIGHT - margin)

    def setup_initial_state(self):
        self.generate_daily_trees()
        for _ in range(self.starting_blobs):
            x, y = self.random_scattered_position()
            self.blobs.append(Blob(x, y, self.species, self.sight_food, self.sight_blob))

    def create_offspring(self, parent1, parent2):
        child_genome = {}
        mask = np.random.randint(2, size=5)
        child_probs = np.clip(np.where(mask, parent1.action_probs, parent2.action_probs) + np.random.normal(0, 0.1, size=5), 0.001, None)
        child_genome['action_probs'] = child_probs / child_probs.sum()
        child_genome['speed'] = max(0.5, (parent1.speed if random.random() < 0.5 else parent2.speed) + random.gauss(0, 0.2))
        child_genome['appetite_threshold'] = max(0, (parent1.appetite_threshold if random.random() < 0.5 else parent2.appetite_threshold) + random.gauss(0, 5.0))
        return Blob(parent1.x, parent1.y, parent1.species, self.sight_food, self.sight_blob, genome=child_genome)

    def handle_collisions(self):
        for blob in self.blobs:
            if blob.energy <= 0: continue
            for apple in self.apples[:]:
                if math.hypot(blob.x - apple.x, blob.y - apple.y) < blob.radius + apple.radius:
                    self.apples.remove(apple)
                    blob.energy = min(ENERGY_MAX, blob.energy + ENERGY_FROM_APPLE)
                    blob.apples_eaten_today += 1

    def manage_apple_spawns(self):
        current_tree_index = self.tick // self.ticks_per_tree_window
        if current_tree_index < len(self.trees):
            active_tree = self.trees[current_tree_index]
            tick_within_window = self.tick % self.ticks_per_tree_window
            apples_to_drop = active_tree.spawn_ticks.count(tick_within_window)
            
            for _ in range(apples_to_drop):
                apple_x = max(10, min(WIDTH - 10, random.gauss(active_tree.x, 25)))
                apple_y = max(10, min(HEIGHT - 10, random.gauss(active_tree.y, 25)))
                self.apples.append(Apple(apple_x, apple_y))

    def end_of_day(self):
        print(f"=== End of Day {self.day} ===")
        self.history.record(self.day, self.blobs)
        if self.live_plot is not None:
            self.live_plot.update(self.history)

        surviving = [b for b in self.blobs if b.energy > 0]
        next_blobs = []

        pct_factor = self.selection_pressure_pct / 100.0
        cutoff = max(1, int(len(surviving) * pct_factor))

       
        total_offspring_needed = max(1, int(len(surviving) * 0.5))

        if self.species == 'implicit':
            if surviving:
                reproducing_pool = random.sample(surviving, cutoff)
                
                for blob in surviving:
                    blob.energy = ENERGY_MAX
                    next_blobs.append(blob)
                    
                for _ in range(total_offspring_needed):
                    parent1 = random.choice(reproducing_pool)
                    partner = random.choice(surviving) if len(surviving) > 1 else parent1
                    next_blobs.append(self.create_offspring(parent1, partner))
                    
        else:
            if surviving:
                for b in surviving: b.score = (b.apples_eaten_today * 3) / (b.energy_spent_today)
                surviving.sort(key=lambda x: x.score, reverse=True)
                
                top_tier = surviving[:cutoff]
                
                for blob in surviving:
                    blob.energy = ENERGY_MAX
                    next_blobs.append(blob)
                    
                for _ in range(total_offspring_needed):
                    parent1 = random.choice(top_tier)
                    partner = random.choice(top_tier) if len(top_tier) > 1 else parent1
                    next_blobs.append(self.create_offspring(parent1, partner))

        self.blobs = next_blobs
        self.apples = []
        self.generate_daily_trees()

        for blob in self.blobs:
            blob.x, blob.y = self.random_scattered_position()
            blob.apples_eaten_today = 0
            blob.energy_spent_today = 0

        self.day += 1
        self.tick = 0

    def run(self):
        running = True
        try:
            while running:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT: running = False

                self.manage_apple_spawns()

                for blob in self.blobs:
                    action = blob.choose_action()
                    blob.move(action, self.apples, self.blobs, self.base_tick_cost)

                self.handle_collisions()

                self.screen.fill(BG_COLOR)
                for tree in self.trees: tree.draw(self.screen)
                for apple in self.apples: apple.draw(self.screen)
                for blob in self.blobs: blob.draw(self.screen)

                alive_count = len([b for b in self.blobs if b.energy > 0])
                ui_text = self.font.render(
                    f"Day: {self.day} | Tick: {self.tick}/{self.day_length_ticks} | Species: {self.species} | Alive: {alive_count}",
                    True, (255, 255, 255)
                )
                self.screen.blit(ui_text, (10, 10))

                pygame.display.flip()
                self.clock.tick(FPS)
                
                self.tick += 1
                if self.tick >= self.day_length_ticks:
                    self.end_of_day()
                
        except KeyboardInterrupt: 
            print(f"\n[System Log] Stopped.")
        finally: 
            if self.live_plot is not None:
                self.live_plot.save_to_disk(self.history, filename=f"evolution_{self.species}.png")
            pygame.quit()


def run_menu():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("Simulation Setup Menu")
    font = pygame.font.SysFont("Arial", 20)
    title_font = pygame.font.SysFont("Arial", 28, bold=True)
    
    params = {
        'species': 'explicit',
        'day_length_ticks': 600,
        'daily_apple_count': 200,
        'starting_blobs': 40,
        'num_trees': 20,
        'sight_food': 100.0,
        'sight_blob': 120.0,
        'selection_pressure_pct': 50
    }

    menu_options = [
        ('species',                "1. Active Blob Species (Click to toggle)"),
        ('day_length_ticks',       "2. Day Length (Ticks)"),
        ('daily_apple_count',      "3. Total Apples Per Day"),
        ('starting_blobs',         "4. Starting Blobs Count"),
        ('num_trees',              "5. Amount of Trees"),
        ('sight_food',             "6. Food Sight Radius"),
        ('sight_blob',             "7. Blob Sight Radius"),
        ('selection_pressure_pct', "8. Selection Pool Size (%)")
    ]

    selected_key = None
    input_buffer = ""

    while True:
        screen.fill((40, 45, 50))
        
        title_surf = title_font.render("Simulation Configuration Menu", True, (255, 255, 255))
        screen.blit(title_surf, (50, 40))
        
        instr_surf = font.render("Click an item to change it. Type numbers for values + hit ENTER.", True, (200, 200, 200))
        screen.blit(instr_surf, (50, 85))

        item_rects = {}
        start_y = 135  
        for idx, (key, label) in enumerate(menu_options):
            current_y = start_y + (idx * 42)
            
            is_active = (selected_key == key)
            text_color = (255, 215, 0) if is_active else (240, 240, 240)
            
            if key == 'species':
                value_text = str(params[key]).upper()
            elif is_active:
                value_text = input_buffer
            else:
                value_text = str(params[key])
                
            display_str = f"{label}:   {value_text}"
            
            txt_surf = font.render(display_str, True, text_color)
            screen.blit(txt_surf, (70, current_y))
            
            extended_hitbox = pygame.Rect(70, current_y, 500, 26)
            item_rects[key] = extended_hitbox

        btn_default = pygame.Rect(70, 495, 280, 45)
        btn_start = pygame.Rect(380, 495, 350, 45)
        
        pygame.draw.rect(screen, (70, 80, 95), btn_default, border_radius=6)
        pygame.draw.rect(screen, (46, 139, 87), btn_start, border_radius=6)
        
        screen.blit(font.render("RUN WITH DEFAULTS", True, (255, 255, 255)), (110, 507))
        screen.blit(font.render("START SIMULATION (CUSTOM)", True, (255, 255, 255)), (420, 507))

        pygame.display.flip()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                return None

            elif event.type == pygame.MOUSEBUTTONDOWN:
                pos = pygame.mouse.get_pos()
                
                clicked_any_field = False
                for key, rect in item_rects.items():
                    if rect.collidepoint(pos):
                        clicked_any_field = True
                        if key == 'species':
                            params['species'] = 'implicit' if params['species'] == 'explicit' else 'explicit'
                            selected_key = None
                        else:
                            selected_key = key
                            input_buffer = ""
                        break
                
                if not clicked_any_field:
                    selected_key = None 

                if btn_default.collidepoint(pos):
                    return params 
                
                if btn_start.collidepoint(pos):
                    return params

            elif event.type == pygame.KEYDOWN and selected_key is not None:
                if event.key == pygame.K_RETURN:
                    if input_buffer.strip():
                        try:
                            if 'radius' in selected_key or 'sight' in selected_key:
                                params[selected_key] = float(input_buffer)
                            else:
                                params[selected_key] = int(input_buffer)
                        except ValueError:
                            pass
                    selected_key = None
                    input_buffer = ""
                elif event.key == pygame.K_BACKSPACE:
                    input_buffer = input_buffer[:-1]
                else:
                    if event.unicode.isdigit() or (event.unicode == '.' and '.' not in input_buffer):
                        input_buffer += event.unicode

    return None


if __name__ == "__main__":
    configured_params = run_menu()
    
    if configured_params is not None:
        sim = Simulation(params=configured_params, seed=42)
        sim.run()