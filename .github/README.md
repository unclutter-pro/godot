# Godot für Auenwacht

Fork von [godotengine/godot](https://github.com/godotengine/godot) mit einer kleinen Änderung am Zeichnen für das Spiel [Auenwacht](https://github.com/mxzinke/auenwacht). Kein offizielles Godot. Fehler hier bitte nicht dort melden.

Der Zweig `auenwacht-4.8` ist Godot 4.8-stable plus ein Commit. `master` bleibt unberührt.

**Was anders ist.** Apples Chips malen in Kacheln. Endet ein Durchgang und der nächste malt weiter, wandert das vierfach geglättete Bild in den Speicher und zurück. Zwei neue Projekteinstellungen sparen das:

| Einstellung | Wirkung |
|---|---|
| `rendering/anti_aliasing/quality/msaa_3d_resolve_in_pass` | Die Kanten werden am Ende des letzten Durchgangs geglättet statt in einem eigenen danach |
| `rendering/renderer/merge_transparent_pass` | Festes, Himmel und Durchsichtiges in einem Durchgang, solange niemand das Bild dazwischen braucht |

**Vorlagen bauen.** Jeder Push auf `auenwacht-*` baut die Exportvorlagen für Mac (Apple-Chip) und Linux (x86_64). Sie hängen 90 Tage am Lauf: `gh run download -R unclutter-pro/godot`.

**Neue Godot-Fassung.** Zweig `auenwacht-X.Y` vom Tag `X.Y-stable` ziehen, die Commits von hier mit `git cherry-pick` darauflegen.

*A fork of Godot with a small rendering change for tile based GPUs. Not an official build.*
