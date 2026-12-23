# Séria L: rýchlosť serverového renderu

Kaggle, Tesla T4 (použitá jedna karta), torch 2.11.0+cu130, gsplat 1.5.3, 23.12.2026.

- `gpu/bench_render.py` spustí `gpu/render_server.py` a prejde všetkých 128 kamier South Building v poradí snímok, 3 opakovania na rozlíšenie, jedna požiadavka naraz, JPEG kvalita 80, zorné pole 60°.
- Náklon kamery (roll) server nepodporuje, preto sa vynechá.
- Klient beží na tom istom počítači: čas požiadavky neobsahuje internet.
- `docs/data/render_speed.csv` je súhrn z logu behu; mediány a 95. percentily v ms, `fps` = počet požiadaviek / súčet ich časov.
- Prvé spustenie gsplat skompiluje CUDA jadrá (tu 311 s); do merania sa nezapočítava.

```bash
python gpu/bench_render.py modely.json latencia_server.csv 3
```
