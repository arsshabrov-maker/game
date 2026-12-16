#%%
import io
import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.offsetbox import AnnotationBbox, OffsetImage
from PIL import Image, ImageDraw
import gradio as gr

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ==============================================================================
# 1. Нейросеть бойца (Энерго-Роутер sqrt(p) / sqrt(1-p))
# ==============================================================================
class GladiatorEnergyNet(nn.Module):
    def __init__(self, in_dim: int = 12, hid: int = 36):
        super().__init__()
        self.enc = nn.Linear(in_dim, hid)
        self.router = nn.Sequential(nn.Linear(hid, 8), nn.GELU(), nn.Linear(8, hid))
        self.defend_branch = nn.Linear(hid, hid)
        self.attack_branch = nn.Linear(hid, hid)
        self.head = nn.Linear(hid, 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.enc(x))
        p = torch.sigmoid(self.router(h))
        f_def = F.gelu(self.defend_branch(h)) * torch.sqrt(p + 1e-6)
        f_atk = F.gelu(self.attack_branch(h)) * torch.sqrt(1.0 - p + 1e-6)
        return torch.tanh(self.head(f_def + f_atk))

# ==============================================================================
# 2. Обработка фото бойца в круглую иконку 56x56 с цветной рамкой
# ==============================================================================
def make_circular_avatar_bytes(pil_img: Image.Image, border_color: str = '#0275d8', size: int = 56) -> bytes:
    img = pil_img.convert('RGBA')
    w, h = img.size
    side = min(w, h)
    img = img.crop(((w - side) // 2, (h - side) // 2, (w + side) // 2, (h + side) // 2))
    img = img.resize((size, size), Image.Resampling.LANCZOS)

    mask = Image.new('L', (size, size), 0)
    ImageDraw.Draw(mask).ellipse((2, 2, size - 2, size - 2), fill=255)

    out = Image.new('RGBA', (size, size), (0, 0, 0, 0))
    out.paste(img, (0, 0), mask=mask)
    ImageDraw.Draw(out).ellipse((1, 1, size - 2, size - 2), outline=border_color, width=4)

    buf = io.BytesIO()
    out.save(buf, format='PNG')
    return buf.getvalue()

# ==============================================================================
# 3. Физика Арены: Классы, Летящие Снаряды, Батуты, Стены и Ядовитое Облако
# ==============================================================================
CLASS_SPECS = {
    'Воин (Меч — мощный ближний бой)': {'range': 1.25, 'dmg_mult': 1.40, 'cd': 4, 'proj_speed': 0.0},
    'Копейщик (Копьё — средний выпад)': {'range': 2.35, 'dmg_mult': 1.10, 'cd': 5, 'proj_speed': 0.0},
    'Маг (Посох — огненные шары)': {'range': 5.20, 'dmg_mult': 0.95, 'cd': 6, 'proj_speed': 0.72},
}

MAP_LAYOUTS = {
    'Арена с батутами и укрытиями': {
        'walls': [(3.6, 5.0, 0.65), (6.4, 5.0, 0.65)],
        'trampolines': [
            (1.8, 1.8, 0.65, 1.9, 1.5),
            (8.2, 8.2, 0.65, -1.9, -1.5),
            (1.8, 8.2, 0.65, 1.7, -1.7),
            (8.2, 1.8, 0.65, -1.7, 1.7),
        ],
    },
    'Чистый лист (Открытая арена)': {
        'walls': [],
        'trampolines': [],
    },
}

class FighterState:
    def __init__(self, cfg: dict, model: GladiatorEnergyNet, start_pos: list, start_angle: float):
        self.name = cfg['name']
        self.color = cfg['color']
        self.cls_name = cfg['cls']
        self.spec = CLASS_SPECS[self.cls_name]

        self.max_hp = 85.0 + cfg['hp_pts'] * 2.5
        self.hp = self.max_hp
        self.atk = 9.0 + cfg['atk_pts'] * 0.48
        self.speed = 0.25 + cfg['spd_pts'] * 0.005
        self.vision = 2.8 + cfg['vis_pts'] * 0.08

        self.model = model
        self.pos = np.array(start_pos, dtype=np.float32)
        self.vel = np.zeros(2, dtype=np.float32)
        self.angle = start_angle
        self.cooldown = 0
        self.dash_flash = 0
        self.trail = [self.pos.copy()]

def get_observations(me: FighterState, enemy: FighterState, map_cfg: dict) -> torch.Tensor:
    readings = []
    for da in (-0.9, -0.45, 0.0, 0.45, 0.9):
        a = me.angle + da
        dv = np.array([np.cos(a), np.sin(a)])
        dist_found = me.vision
        for st in np.linspace(0.25, me.vision, 10):
            p = me.pos + dv * st
            if p[0] <= 0.25 or p[0] >= 9.75 or p[1] <= 0.25 or p[1] >= 9.75:
                dist_found = st
                break
            for wx, wy, wr in map_cfg['walls']:
                if np.linalg.norm(p - np.array([wx, wy])) <= wr:
                    dist_found = st
                    break
            if dist_found < me.vision:
                break
        readings.append(dist_found / me.vision)

    diff_e = enemy.pos - me.pos
    dist_e = float(np.linalg.norm(diff_e)) + 1e-6
    ang_e = np.arctan2(diff_e[1], diff_e[0]) - me.angle
    vis_f = 1.0 if dist_e <= me.vision * 1.45 else 0.25
    readings.extend([np.sin(ang_e) * vis_f, np.cos(ang_e) * vis_f, min(1.0, dist_e / 10.0)])

    diff_c = np.array([5.0, 5.0]) - me.pos
    dist_c = float(np.linalg.norm(diff_c)) + 1e-6
    ang_c = np.arctan2(diff_c[1], diff_c[0]) - me.angle
    readings.extend([np.sin(ang_c), np.cos(ang_c), min(1.0, dist_c / 7.0), me.hp / me.max_hp])
    return torch.tensor(readings, dtype=torch.float32, device=device).unsqueeze(0)

def simulate_duel(cfg1: dict, net1: GladiatorEnergyNet, cfg2: dict, net2: GladiatorEnergyNet, map_name: str, max_steps: int = 95, record_frames: bool = False):
    map_cfg = MAP_LAYOUTS[map_name]
    f1 = FighterState(cfg1, net1, [2.0, 4.5], 0.0)
    f2 = FighterState(cfg2, net2, [8.0, 5.5], math.pi)

    projectiles = []  # [pos_x, pos_y, vx, vy, dmg, owner_id, color, ttl]
    frames_history = []

    with torch.no_grad():
        for step in range(max_steps):
            zone_r = max(1.3, 6.7 - step * 0.056)
            melee_hits = []

            for idx_f, (me, enemy) in enumerate(((f1, f2), (f2, f1))):
                if me.hp <= 0:
                    continue
                act = me.model(get_observations(me, enemy, map_cfg))[0].cpu().numpy()
                me.angle += float(act[0]) * 0.45
                spd = me.speed * (0.65 + 0.65 * max(0.0, float(act[1])))

                if me.dash_flash > 0:
                    me.dash_flash -= 1
                if act[3] > 0.60 and me.cooldown == 0:
                    spd *= 1.95
                    me.cooldown = 4
                    me.dash_flash = 2

                me.pos = me.pos + np.array([np.cos(me.angle), np.sin(me.angle)]) * spd + me.vel
                me.vel *= 0.62

                for tx, ty, tr, ivx, ivy in map_cfg['trampolines']:
                    if np.linalg.norm(me.pos - np.array([tx, ty])) <= tr + 0.25:
                        me.vel = np.array([ivx, ivy], dtype=np.float32)

                me.pos = np.clip(me.pos, 0.35, 9.65)
                for wx, wy, wr in map_cfg['walls']:
                    dw = me.pos - np.array([wx, wy])
                    dist_w = np.linalg.norm(dw)
                    if dist_w < wr + 0.25:
                        me.pos = np.array([wx, wy]) + (dw / (dist_w + 1e-6)) * (wr + 0.26)

                if np.linalg.norm(me.pos - np.array([5.0, 5.0])) > zone_r:
                    me.hp -= 3.5

                if me.cooldown > 0:
                    me.cooldown -= 1

                dist_e = np.linalg.norm(enemy.pos - me.pos)
                if act[2] > 0.05 and me.cooldown == 0 and dist_e <= me.spec['range']:
                    dmg = me.atk * me.spec['dmg_mult']
                    me.cooldown = me.spec['cd']
                    if me.spec['proj_speed'] > 0:
                        # Маг запускает летящий огненный шар в сторону врага!
                        dir_shot = (enemy.pos - me.pos) / (dist_e + 1e-6)
                        projectiles.append([
                            me.pos[0], me.pos[1],
                            dir_shot[0] * me.spec['proj_speed'], dir_shot[1] * me.spec['proj_speed'],
                            dmg, idx_f, me.color, 10
                        ])
                    else:
                        # Ближний или средний удар мечом / копьём
                        enemy.hp -= dmg
                        melee_hits.append((me.pos.copy(), enemy.pos.copy(), me.color, me.spec['range']))

                me.trail.append(me.pos.copy())

            # Обновление полёта снарядов магов
            active_projs = []
            for p in projectiles:
                p[0] += p[2]
                p[1] += p[3]
                p[7] -= 1
                p_pos = np.array([p[0], p[1]])
                target = f2 if p[5] == 0 else f1

                # Попадание в стену
                hit_wall = any(np.linalg.norm(p_pos - np.array([wx, wy])) <= wr for wx, wy, wr in map_cfg['walls'])
                if hit_wall or p[0] < 0.2 or p[0] > 9.8 or p[1] < 0.2 or p[1] > 9.8 or p[7] <= 0:
                    continue
                # Попадание во врага!
                if np.linalg.norm(p_pos - target.pos) <= 0.48:
                    target.hp -= p[4]
                    melee_hits.append((p_pos, target.pos.copy(), p[6], 0.6))
                    continue
                active_projs.append(p)
            projectiles = active_projs

            if record_frames:
                frames_history.append({
                    'p1': f1.pos.copy(), 'hp1': max(0.0, f1.hp), 'dash1': f1.dash_flash > 0, 'tr1': np.array(f1.trail[-12:]),
                    'p2': f2.pos.copy(), 'hp2': max(0.0, f2.hp), 'dash2': f2.dash_flash > 0, 'tr2': np.array(f2.trail[-12:]),
                    'zone_r': zone_r,
                    'projs': [list(pr) for pr in projectiles],
                    'hits': list(melee_hits),
                })

            if f1.hp <= 0 or f2.hp <= 0:
                break

    return f1, f2, frames_history, step + 1

# ==============================================================================
# ==============================================================================
# 4. Кузница бойца (с загрузкой фото-аватарки и обучением против подвижного спарринга)
# ==============================================================================
def train_gladiator(name: str, color: str, cls_name: str, hp_p: int, atk_p: int, spd_p: int, vis_p: int, auto_stats: bool, avatar_pil, map_name: str, generations: int):
    if auto_stats:
        if 'Воин' in cls_name:
            hp_p, atk_p, spd_p, vis_p = 40, 30, 20, 10
        elif 'Копейщик' in cls_name:
            hp_p, atk_p, spd_p, vis_p = 25, 30, 25, 20
        else:
            hp_p, atk_p, spd_p, vis_p = 15, 30, 20, 35
    else:
        tot = max(1, hp_p + atk_p + spd_p + vis_p)
        hp_p = int(round(hp_p * 100 / tot))
        atk_p = int(round(atk_p * 100 / tot))
        spd_p = int(round(spd_p * 100 / tot))
        vis_p = 100 - (hp_p + atk_p + spd_p)

    cfg = {
        'name': name.strip() or 'Безымянный Гладиатор',
        'color': color,
        'cls': cls_name,
        'hp_pts': hp_p,
        'atk_pts': atk_p,
        'spd_pts': spd_p,
        'vis_pts': vis_p,
    }

    avatar_bytes = make_circular_avatar_bytes(avatar_pil, border_color=color) if avatar_pil is not None else None

    best_net = GladiatorEnergyNet().to(device)
    best_w = {k: v.clone() for k, v in best_net.state_dict().items()}

    # Подвижный спарринг-партнёр с ненулевыми весами, чтобы боец учился уклоняться и догонять!
    torch.manual_seed(101)
    dummy_cfg = {'name': 'Спарринг', 'color': '#888888', 'cls': 'Копейщик (Копьё — средний выпад)', 'hp_pts': 25, 'atk_pts': 25, 'spd_pts': 25, 'vis_pts': 25}
    dummy_net = GladiatorEnergyNet().to(device)

    def fitness(cand_net):
        f1, f2, _, _ = simulate_duel(cfg, cand_net, dummy_cfg, dummy_net, map_name, max_steps=85, record_frames=False)
        return (f1.hp - f2.hp) + (160.0 if f2.hp <= 0 else 0.0) - (110.0 if f1.hp <= 0 else 0.0)

    best_fit = fitness(best_net)
    for _ in range(int(generations)):
        cand = GladiatorEnergyNet().to(device)
        cand.load_state_dict(best_w)
        with torch.no_grad():
            for p in cand.parameters():
                p.add_(torch.randn_like(p) * 0.14)
        sc = fitness(cand)
        if sc > best_fit:
            best_fit = sc
            best_w = {k: v.clone() for k, v in cand.state_dict().items()}

    best_net.load_state_dict(best_w)
    safe_name = ''.join(c if c.isalnum() else '_' for c in cfg['name'])
    out_file = f"{safe_name}_fighter.pt"
    torch.save({'cfg': cfg, 'weights': best_net.state_dict(), 'avatar_png': avatar_bytes}, out_file)

    summary = (
        f"Боец «{cfg['name']}» готов! Файл: {out_file} (Аватарка: {'Да' if avatar_bytes else 'Стандарт'})\n"
        f"Класс: {cls_name} | Характеристики: HP={hp_p}, ATK={atk_p}, SPD={spd_p}, VIS={vis_p}\n"
        f"Рейтинг тренировки: {best_fit:.1f}"
    )
    return out_file, summary

# ==============================================================================
# 5. Генерация живого .GIF видеоповтора динамичного сражения
# ==============================================================================
def run_dynamic_battle_gif(file1, file2, map_name: str):
    if file1 is None or file2 is None:
        return None, 'Загрузите файлы обоих бойцов (.pt)!'

    d1 = torch.load(file1.name if hasattr(file1, 'name') else str(file1), map_location=device)
    d2 = torch.load(file2.name if hasattr(file2, 'name') else str(file2), map_location=device)

    net1, net2 = GladiatorEnergyNet().to(device), GladiatorEnergyNet().to(device)
    net1.load_state_dict(d1['weights'])
    net2.load_state_dict(d2['weights'])

    f1, f2, history, total_steps = simulate_duel(d1['cfg'], net1, d2['cfg'], net2, map_name, max_steps=95, record_frames=True)
    map_cfg = MAP_LAYOUTS[map_name]

    av1_img = Image.open(io.BytesIO(d1['avatar_png'])) if d1.get('avatar_png') else None
    av2_img = Image.open(io.BytesIO(d2['avatar_png'])) if d2.get('avatar_png') else None

    pil_frames = []
    # Берём каждый 2-й кадр для плавной и быстрой GIF-анимации (~45 кадров)
    sampled_hist = history[::2] + [history[-1]] * 4

    for fr in sampled_hist:
        fig, ax = plt.subplots(figsize=(5.2, 5.2))
        ax.set_xlim(0, 10)
        ax.set_ylim(0, 10)
        ax.set_facecolor('#eef2f5')
        ax.set_xticks([])
        ax.set_yticks([])

        # Ядовитое облако и безопасный круг
        ax.add_patch(plt.Rectangle((0, 0), 10, 10, color='#5cb85c', alpha=0.25))
        ax.add_patch(plt.Circle((5.0, 5.0), fr['zone_r'], color='#ffffff', alpha=0.96))
        ax.add_patch(plt.Circle((5.0, 5.0), fr['zone_r'], color='#5cb85c', fill=False, linestyle='--', linewidth=2))

        for wx, wy, wr in map_cfg['walls']:
            ax.add_patch(plt.Circle((wx, wy), wr, color='#343a40', alpha=0.88))
        for tx, ty, tr, ivx, ivy in map_cfg['trampolines']:
            ax.add_patch(plt.Circle((tx, ty), tr, color='#f0ad4e', alpha=0.85))
            ax.arrow(tx, ty, ivx * 0.35, ivy * 0.35, head_width=0.22, color='#d9534f')

        # Хвосты движения
        ax.plot(fr['tr1'][:, 0], fr['tr1'][:, 1], color=f1.color, alpha=0.45, linewidth=2.5)
        ax.plot(fr['tr2'][:, 0], fr['tr2'][:, 1], color=f2.color, alpha=0.45, linewidth=2.5)

        # Летящие огненные шары магов
        for pr in fr['projs']:
            ax.scatter([pr[0]], [pr[1]], color=pr[6], s=95, edgecolors='yellow', linewidth=1.5, zorder=7)

        # Вспышки ударов меча/копья и попаданий
        for h_start, h_end, h_col, _ in fr['hits']:
            ax.plot([h_start[0], h_end[0]], [h_start[1], h_end[1]], color=h_col, linewidth=3.5, alpha=0.85, zorder=8)
            ax.scatter([h_end[0]], [h_end[1]], color='orange', s=180, marker='*', zorder=9)

        # Отрисовка обоих бойцов (с аватарками или маркерами) + полоски HP над головой
        for pos, hp_val, max_hp, col, av, is_dash in (
            (fr['p1'], fr['hp1'], f1.max_hp, f1.color, av1_img, fr['dash1']),
            (fr['p2'], fr['hp2'], f2.max_hp, f2.color, av2_img, fr['dash2']),
        ):
            if is_dash:
                ax.add_patch(plt.Circle((pos[0], pos[1]), 0.55, color=col, alpha=0.3))
            if av is not None:
                ab = AnnotationBbox(OffsetImage(av, zoom=0.48), (pos[0], pos[1]), frameon=False, zorder=6)
                ax.add_artist(ab)
            else:
                ax.scatter([pos[0]], [pos[1]], color=col, s=170, edgecolors='black', linewidth=1.5, zorder=6)

            # Полоска здоровья (HP Bar) прямо над бойцом
            hp_pct = max(0.0, hp_val / max_hp)
            ax.plot([pos[0] - 0.45, pos[0] + 0.45], [pos[1] + 0.55, pos[1] + 0.55], color='#cccccc', linewidth=4, zorder=10)
            ax.plot([pos[0] - 0.45, pos[0] - 0.45 + 0.9 * hp_pct], [pos[1] + 0.55, pos[1] + 0.55], color=col, linewidth=4, zorder=11)

        ax.set_title(f"{f1.name} ({fr['hp1']:.0f} HP)  VS  {f2.name} ({fr['hp2']:.0f} HP)", fontsize=10, fontweight='bold')
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=95, bbox_inches='tight')
        plt.close(fig)
        buf.seek(0)
        pil_frames.append(Image.open(buf).convert('P', palette=Image.ADAPTIVE))

    gif_path = 'dynamic_battle_replay.gif'
    pil_frames[0].save(gif_path, save_all=True, append_images=pil_frames[1:], duration=90, loop=0)

    winner = f1.name if f1.hp > f2.hp else (f2.name if f2.hp > f1.hp else 'Ничья!')
    log = (
        f"ПОБЕДИТЕЛЬ: {winner} (Бой длился {total_steps} шагов)\n"
        f"1) {f1.name} [{f1.cls_name}] -> Осталось HP: {max(0, f1.hp):.0f} / {f1.max_hp:.0f}\n"
        f"2) {f2.name} [{f2.cls_name}] -> Осталось HP: {max(0, f2.hp):.0f} / {f2.max_hp:.0f}"
    )
    return gif_path, log

# ==============================================================================
# 6. Веб-интерфейс игры
# ==============================================================================
with gr.Blocks(title='AI Arena: Динамичные бои гладиаторов') as demo:
    gr.Markdown('# AI Arena: Динамичные бои ИИ-гладиаторов (GIF-реплеи + Батуты + Аватарки)')

    with gr.Tab('1. Кузница бойца (Создание и обучение)'):
        with gr.Row():
            name_in = gr.Textbox(value='Огненный Маг', label='Имя бойца')
            color_in = gr.ColorPicker(value='#0275d8', label='Цвет команды')
            cls_in = gr.Dropdown(choices=list(CLASS_SPECS.keys()), value='Маг (Посох — огненные шары)', label='Класс и оружие')

        with gr.Row():
            avatar_in = gr.Image(type='pil', label='Загрузите фото/аватарку бойца (необязательно)', height=160)
            with gr.Column():
                hp_s = gr.Slider(0, 100, value=20, step=5, label='Здоровье (HP)')
                atk_s = gr.Slider(0, 100, value=35, step=5, label='Урон (ATK)')
                spd_s = gr.Slider(0, 100, value=20, step=5, label='Скорость (SPD)')
                vis_s = gr.Slider(0, 100, value=25, step=5, label='Дальновидность (Vision)')
                auto_chk = gr.Checkbox(value=False, label='Авто-распределение 100 очков от ИИ')

        with gr.Row():
            tr_map = gr.Dropdown(choices=list(MAP_LAYOUTS.keys()), value='Арена с батутами и укрытиями', label='Локация тренировки')
            gen_s = gr.Slider(40, 200, value=100, step=20, label='Поколения обучения')

        train_btn = gr.Button('Обучить бойца и скачать файл (.PT)', variant='primary')
        fighter_file_out = gr.File(label='Файл бойца (.pt — включает нейросеть и аватарку)')
        train_log = gr.Textbox(label='Паспорт бойца', lines=3)

        train_btn.click(
            fn=train_gladiator,
            inputs=[name_in, color_in, cls_in, hp_s, atk_s, spd_s, vis_s, auto_chk, avatar_in, tr_map, gen_s],
            outputs=[fighter_file_out, train_log],
        )

    with gr.Tab('2. Арена сражений (Живой GIF-реплей)'):
        with gr.Row():
            f1_in = gr.File(file_types=['.pt'], label='Боец 1 (.pt)')
            f2_in = gr.File(file_types=['.pt'], label='Боец 2 (.pt друга)')
        battle_map = gr.Dropdown(choices=list(MAP_LAYOUTS.keys()), value='Арена с батутами и укрытиями', label='Локация битвы')
        fight_btn = gr.Button('Запустить динамичный бой!', variant='primary')
        arena_gif = gr.Image(label='Видеоповтор сражения (GIF)')
        battle_log = gr.Textbox(label='Хроника поединка', lines=3)

        fight_btn.click(fn=run_dynamic_battle_gif, inputs=[f1_in, f2_in, battle_map], outputs=[arena_gif, battle_log])

demo.launch(inline=True, share=False)
