"""Poprawianie wzorca bil (wzorzec_bile.json) na jednym z obrazów.

Uruchomienie (z katalogu lab-04):
    ../.venv/bin/python anotuj_bile.py mcgill      # albo trump, zhao, mcgill2

Klawisze i mysz:
    lewy klik   nowa bila; punkt przeskakuje na środek wykrytego okręgu, jeśli ten jest bliżej niż SNAP px
                (okręgi metody końcowej z Lab4_Hough.ipynb: różnica od sukna + kanał L), w przeciwnym razie zostaje kliknięty punkt
    prawy klik  usunięcie najbliższej bili
    u           cofnięcie ostatniej zmiany
    c           wykryte okręgi włącz / wyłącz
    s           zapis do wzorzec_bile.json (przy pierwszym zapisie kopia w wzorzec_bile.json.bak)
    q           wyjście (pyta o zapis, jeśli są niezapisane zmiany)
Powiększanie i przesuwanie: lupa i strzałki na pasku narzędzi; gdy są włączone, kliknięcia nie edytują.
Po zapisie trzeba przeliczyć notebook.
"""
import ast
import json
import shutil
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import nbformat
import numpy as np

HERE = Path(__file__).parent
GT_FILE = HERE / 'wzorzec_bile.json'
NB_FILE = HERE / 'Lab4_Hough.ipynb'
NAMES = ['mcgill', 'trump', 'zhao', 'mcgill2']
PICK, SNAP = 12, 10  # px: trafienie w istniejącą bilę, przyciąganie do wykrytego okręgu


def save(gt, path=None):
    """Zapis w układzie pliku: jedna linia na obraz."""
    lines = [f'  "{k}": {json.dumps(v)}' + (',' if i < len(gt) - 1 else '') for i, (k, v) in enumerate(gt.items())]
    (path or GT_FILE).write_text('\n'.join(['{'] + lines + ['}']) + '\n')


def notebook_functions():
    """Definicje funkcji ze wszystkich komórek notebooka (bez uruchamiania eksperymentów)."""
    ns = dict(cv2=cv2, np=np)
    for c in nbformat.read(NB_FILE, as_version=4).cells:
        if c.cell_type != 'code':
            continue
        try:
            tree = ast.parse('\n'.join(l for l in c.source.splitlines() if not l.lstrip().startswith('%')))
        except SyntaxError:
            continue
        exec(compile(ast.Module([n for n in tree.body if isinstance(n, ast.FunctionDef)], []), str(NB_FILE), 'exec'), ns)
    return ns


class Annotator:
    def __init__(self, name):
        self.name, self.gt = name, json.loads(GT_FILE.read_text())
        self.img = cv2.imread(str(HERE / f'{name}.png'))
        f = notebook_functions()
        r = f['detect'](self.img)
        self.circles = f['merge'](r['circles'], f['circles_L'](self.img, r['bands'])[0]) if 'merge' in f else r['circles']
        self.history, self.dirty, self.backed_up = [], False, False

        self.fig, self.ax = plt.subplots(figsize=(15, 9), constrained_layout=True)
        self.ax.imshow(self.img[..., ::-1]); self.ax.axis('off')
        self.circle_artists = [self.ax.add_patch(plt.Circle((x, y), r, fill=False, color='c', lw=1)) for x, y, r in self.circles]
        self.scatter = self.ax.scatter([], [], s=60, marker='x', c='yellow', linewidths=2, zorder=3)
        self.fig.canvas.mpl_connect('button_press_event', self.on_click)
        self.fig.canvas.mpl_connect('key_press_event', self.on_key)
        self.fig.canvas.mpl_connect('close_event', lambda e: self.ask_save())
        self.redraw()

    @staticmethod
    def nearest(x, y, pts, radius):
        if len(pts) == 0:
            return None
        d = np.hypot(np.asarray(pts)[:, 0] - x, np.asarray(pts)[:, 1] - y)
        return int(d.argmin()) if d.min() <= radius else None

    def on_click(self, e):
        if e.inaxes is not self.ax or getattr(self.fig.canvas.toolbar, 'mode', '') or e.xdata is None:
            return
        P = self.gt[self.name]
        if e.button == 1:
            j = self.nearest(e.xdata, e.ydata, self.circles[:, :2], SNAP)
            p = [int(round(self.circles[j, 0])), int(round(self.circles[j, 1]))] if j is not None else [int(round(e.xdata)), int(round(e.ydata))]
            if self.nearest(*p, P, PICK) is not None:
                print(f'{p}: bila już jest we wzorcu')
                return
            P.append(p); self.history.append(('add', len(P) - 1, p))
            self.change(f'dodana {p}' + (' (środek okręgu)' if j is not None else ''))
        elif e.button == 3:
            i = self.nearest(e.xdata, e.ydata, P, PICK)
            if i is not None:
                p = P.pop(i); self.history.append(('del', i, p))
                self.change(f'usunięta {p}')

    def change(self, msg):
        self.dirty = True
        print(msg)
        self.redraw()

    def undo(self):
        if not self.history:
            return
        op, i, p = self.history.pop()
        P = self.gt[self.name]
        P.pop(i) if op == 'add' else P.insert(i, p)
        self.change(f'cofnięto: {op} {p}')

    def on_key(self, e):
        if e.key == 'u':
            self.undo()
        elif e.key == 'c':
            for a in self.circle_artists:
                a.set_visible(not a.get_visible())
            self.fig.canvas.draw_idle()
        elif e.key == 's':
            self.save()
        elif e.key == 'q':
            plt.close(self.fig)

    def save(self):
        if not self.backed_up:
            shutil.copy(GT_FILE, GT_FILE.with_suffix('.json.bak'))
            self.backed_up = True
        gt = json.loads(GT_FILE.read_text())  # świeży odczyt: zmieniamy tylko bieżący obraz
        gt[self.name] = self.gt[self.name]
        save(gt)
        self.dirty = False
        print(f'zapisano {GT_FILE.name}: {self.name} {len(gt[self.name])} bil; przelicz notebook')
        self.redraw()

    def ask_save(self):
        if self.dirty and input('Niezapisane zmiany. Zapisać? [t/n] ').strip().lower().startswith('t'):
            self.save()

    def redraw(self):
        P = self.gt[self.name]
        self.scatter.set_offsets(np.array(P, float).reshape(-1, 2))
        self.ax.set_title(f'{self.name}{" *" if self.dirty else ""} | bil we wzorcu: {len(P)}, wykrytych okręgów: {len(self.circles)}\n'
                          'lewy: dodaj, prawy: usuń, u: cofnij, c: okręgi, s: zapisz, q: wyjdź')
        self.fig.canvas.draw_idle()


if __name__ == '__main__':
    if len(sys.argv) != 2 or sys.argv[1] not in NAMES:
        sys.exit(f'użycie: python {Path(__file__).name} {"|".join(NAMES)}')
    Annotator(sys.argv[1])
    plt.show()
