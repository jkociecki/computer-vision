"""Poprawianie wzorca larw (wzorzec.json) na obrazie calib albo test.

Uruchomienie (z katalogu lab-04):
    ../.venv/bin/python anotuj.py calib
    ../.venv/bin/python anotuj.py test

Klawisze i mysz:
    1 / 2 / 3 / 4   wybór klasy: single / merged / molt / other
    lewy klik       na istniejącym punkcie: zmiana jego klasy na wybraną (współrzędne bez zmian);
                    w innym miejscu: nowy punkt wybranej klasy, przyciągnięty do maksimum
                    transformaty odległości klikniętego bloba (jak w oryginalnym wzorcu)
    prawy klik      usunięcie najbliższego punktu
    u               cofnięcie ostatniej zmiany
    c               kontury blobów włącz / wyłącz
    s               zapis do wzorzec.json (przy pierwszym zapisie kopia w wzorzec.json.bak)
    q               wyjście (pyta o zapis, jeśli są niezapisane zmiany)
Powiększanie i przesuwanie: lupa i strzałki na pasku narzędzi; gdy są włączone, kliknięcia nie edytują.
"""
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).parent
GT_FILE = HERE / 'wzorzec.json'
IMAGES = {'calib': 'proc_20221213112112426_image0.jpg', 'test': 'proc_20221213112219030_image0.jpg'}
CLASSES = {'single': 'tab:green', 'merged': 'tab:red', 'molt': 'tab:orange', 'other': 'tab:purple'}
KEYS = dict(zip('1234', CLASSES))
PICK = 15  # promień (px obrazu), w którym klik trafia w istniejący punkt


def binarize(img):
    """Ta sama binaryzacja co w notebooku: S > Otsu, H < 40 lub H >= 170, otwarcie i zamknięcie kołem 5×5."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    t = cv2.threshold(hsv[..., 1], 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[0]
    m = ((hsv[..., 1] > t) & ((hsv[..., 0] < 40) | (hsv[..., 0] >= 170))).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    return cv2.morphologyEx(cv2.morphologyEx(m, cv2.MORPH_OPEN, k), cv2.MORPH_CLOSE, k)


def save(gt, path=None):
    """Zapis w układzie oryginalnego pliku: jedna linia na klasę."""
    lines = ['{']
    for i, (name, classes) in enumerate(gt.items()):
        lines.append(f'  "{name}": {{')
        for j, (cls, pts) in enumerate(classes.items()):
            lines.append(f'    "{cls}": {json.dumps(pts)}' + (',' if j < len(classes) - 1 else ''))
        lines.append('  }' + (',' if i < len(gt) - 1 else ''))
    (path or GT_FILE).write_text('\n'.join(lines + ['}']) + '\n')


class Annotator:
    def __init__(self, name):
        self.name, self.gt = name, json.loads(GT_FILE.read_text())
        self.img = cv2.imread(str(HERE / IMAGES[name]))
        mask = binarize(self.img)
        _, self.labels = cv2.connectedComponents(mask)
        self.dt = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
        self.contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]
        self.cls, self.history, self.dirty, self.backed_up, self.show_contours = 'single', [], False, False, True

        self.fig, self.ax = plt.subplots(figsize=(14, 10), constrained_layout=True)
        self.ax.imshow(self.img[..., ::-1]); self.ax.axis('off')
        self.contour_artists = [self.ax.plot(*np.vstack([c[:, 0], c[:1, 0]]).T, 'c-', lw=0.6)[0] for c in self.contours if cv2.contourArea(c) >= 300]
        self.scatter = {c: self.ax.scatter([], [], s=40, c=col, edgecolors='k', zorder=3) for c, col in CLASSES.items()}
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.fig.canvas.mpl_connect('close_event', lambda e: self.ask_save())
        self.redraw()

    def points(self):
        return [(c, i, p) for c, P in self.gt[self.name].items() for i, p in enumerate(P)]

    def nearest(self, x, y):
        pts = self.points()
        if not pts:
            return None
        c, i, p = min(pts, key=lambda t: np.hypot(t[2][0] - x, t[2][1] - y))
        return (c, i) if np.hypot(p[0] - x, p[1] - y) <= PICK else None

    def snap(self, x, y):
        """Maksimum transformaty odległości w blobie pod kliknięciem; poza blobem sam klik."""
        lab = self.labels[y, x]
        if lab == 0:
            return [x, y]
        d = np.where(self.labels == lab, self.dt, -1)
        py, px = np.unravel_index(np.argmax(d), d.shape)
        return [int(px), int(py)]

    def change(self, msg):
        self.dirty = True
        print(msg)
        self.redraw()

    def on_click(self, e):
        if e.inaxes is not self.ax or getattr(self.fig.canvas.toolbar, "mode", "") or e.xdata is None:
            return
        x, y = int(round(e.xdata)), int(round(e.ydata))
        G, hit = self.gt[self.name], self.nearest(x, y)
        if e.button == 1 and hit:
            c, i = hit
            if c == self.cls:
                return
            p = G[c].pop(i); G[self.cls].append(p)
            self.history.append(('move', c, i, self.cls, p))
            self.change(f'{p}: {c} -> {self.cls}')
        elif e.button == 1:
            p = self.snap(x, y)
            G[self.cls].append(p)
            self.history.append(('add', self.cls, p))
            self.change(f'dodany {p} jako {self.cls}')
        elif e.button == 3 and hit:
            c, i = hit
            p = G[c].pop(i)
            self.history.append(('del', c, i, p))
            self.change(f'usunięty {p} z {c}')

    def undo(self):
        if not self.history:
            return
        G, h = self.gt[self.name], self.history.pop()
        if h[0] == 'move':
            _, c, i, new, p = h
            G[new].remove(p); G[c].insert(i, p)
        elif h[0] == 'add':
            G[h[1]].remove(h[2])
        else:
            G[h[1]].insert(h[2], h[3])
        self.change(f'cofnięto: {h[0]}')

    def on_key(self, e):
        if e.key in KEYS:
            self.cls = KEYS[e.key]; self.redraw()
        elif e.key == 'u':
            self.undo()
        elif e.key == 'c':
            self.show_contours = not self.show_contours
            for a in self.contour_artists:
                a.set_visible(self.show_contours)
            self.fig.canvas.draw_idle()
        elif e.key == 's':
            self.save()
        elif e.key == 'q':
            plt.close(self.fig)

    def save(self):
        if not self.backed_up:
            shutil.copy(GT_FILE, GT_FILE.with_suffix('.json.bak'))
            self.backed_up = True
        save(self.gt)
        self.dirty = False
        print('zapisano', GT_FILE, {c: len(P) for c, P in self.gt[self.name].items()})
        self.redraw()

    def ask_save(self):
        if self.dirty and input('Niezapisane zmiany. Zapisać? [t/n] ').strip().lower().startswith('t'):
            self.save()

    def redraw(self):
        G = self.gt[self.name]
        for c, sc in self.scatter.items():
            sc.set_offsets(np.array(G[c]).reshape(-1, 2))
        counts = ', '.join(f'{k} {c}: {len(G[c])}' for k, c in KEYS.items())
        self.ax.set_title(f'{self.name}{" *" if self.dirty else ""} | klasa: {self.cls.upper()} | {counts}\n'
                          'lewy: zmiana klasy / nowy punkt, prawy: usuń, u: cofnij, c: kontury, s: zapisz, q: wyjdź')
        self.fig.canvas.draw_idle()


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in IMAGES:
        sys.exit(f'użycie: python {Path(__file__).name} {"|".join(IMAGES)}')
    Annotator(sys.argv[1])
    plt.show()
