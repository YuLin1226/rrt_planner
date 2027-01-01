# RRT PLANNER

[English](README.md) | **繁體中文**

雙輪轉向、雙輪驅動機器人（generalized bicycle model, GBM）的多模式、G2 連續軌跡規劃。
概念來自 Chen, Huang & Chan (2024), *A path planner enabling second-order continuity across
multiple motion modes of the generalized bicycle model*。
論文全文在根目錄的 PDF；每一項優化的原因與效果見 [docs/OPTIMIZATIONS.md](docs/OPTIMIZATIONS.md)。

| 目錄 | 內容 |
|---|---|
| `gbm_planner/` | 重寫後的規劃器 |
| `maps/`, `tests/`, `benchmarks/` | 地圖、測試、與舊版的比較 |
| `GBM_RRT/`, `bi_rrt.py` | 論文當時的程式，未修改，只作為 benchmark 的對照組 |

## 使用

```
pip install -r requirements.txt
python -m gbm_planner maps/cluttered_env.png --goal 14.4 7.4 90 --plot out.png --csv out.csv
python -m gbm_planner maps/narrow_passage.png --goal 15.18 8.18 --tol 1 --no-stop     # 論文的設定
python -m pytest tests
python benchmarks/compare.py --jobs 4        # 約 2–3 分鐘；--report 只印已存的結果
```

```python
from gbm_planner import Environment, Goal, Options, Planner, Robot
env = Environment.from_png("maps/cluttered_env.png", Robot())
plan = Planner(env).plan((1, 1, 0), Goal(14.4, 7.4, yaw=1.57), Options())
plan.trajectory.commands(t)       # 任意時刻的 δf, δr, Vf, Vr 與其變化率
plan.trajectory.polynomials()     # 論文格式的 (a, b, c)
```

`Options`：`front_end="birrt"` 改用雙向 RRT，`thorough=True` 比較多條路線，`generalize=True` 開放一般 Ackermann 模式。

## 方法

論文的核心是：輪子狀態用一對二次多項式描述，兩端變化率為零，所以模式可以平滑銜接。重寫版從這點再推三步。

1. **兩端變化率為零，代表一段運動只由頭尾兩個輪子狀態決定，與歷史無關。** 因此節點擴展可以預先算成一張表
   （約 1250 個 primitive，22 ms），搜尋時只做查表和剛體變換。
2. **同一張表反著讀，就是精確的反向擴展。** 論文結論提到雙向 RRT 難以同時維持路徑與控制的連續；這裡只連接輪子狀態
   *完全相同* 的兩個節點，控制連續自動成立，剩下的小段位姿誤差交給後端消除。
3. **節點狀態和每段時間可以是連續變數。** 後端固定多項式形式，用 SLP 直接最小化時間。連續性內建在參數化裡，
   過程中每一步都是平滑軌跡。

流程：`search.py`（加權 A* 或 Bi-RRT）→ `optimize.py` → `validate.py`（獨立重播與碰撞檢查，沒通過就不算成功）。

### 論文沒有涵蓋、這裡補上的條件

- **曲率有界。** 多項式 C1 只保證速度不為零時曲率連續；速度趨近零時若還在轉向，曲率會趨近無限大。
  規則是：起步與停車的那一段不轉向，停止時可以原地轉輪，其餘路段限制 `|κ| ≤ kappa_max`（預設 5 1/m）。
- **一般 Ackermann 模式（論文 Eq. 4）。** `Vf cos δf = Vr cos δr` 時 crab 與 tangential 都是它的特例，切換不必經過 δ = 0。
  實測只省 0–0.3% 的時間，但轉向量較少，所以預設關閉。

## 舊版 review

| 問題 | 位置 | 影響 |
|---|---|---|
| `linspace(0, h, n)` 有 n−1 個間隔，卻累加 n 次 | `rrt.py` `computeNextNodePose`、`getTraversedPoses`，`viz.py` | 節點位姿多走 3.4%，碰撞檢查多走 25%。照輸出的多項式執行，終點平均偏 0.5 m |
| `selectBestNode(candidates=candidates)` 應為 `all_candidates` | `rrt.py` `nodeExpand` | k 個近鄰只有最後一個（最遠的）有作用 |
| 速度方向沒有加上 yaw，角度差沒有 wrap | `rrt.py` `chechReachability` | 與論文 Eq. 25 不符，會誤刪可用節點 |
| `flag_2` 檢查的仍是前輪 | `makeSwitchNodeFromDifferentialToCrab` | 後輪加速度可能超限 |
| 從起點進入 differential 時，輪角直接由 0 變 90° | `makeDifferentialNodeCandidates` | 起點控制不連續 |
| 每個候選都 deepcopy 整張地圖再加總 | `checkVehicleGeometryCollision` | 主要的時間成本 |
| 超出地圖的部分被裁掉，不算碰撞 | 同上 | 只靠地圖邊框的黑線擋住 |
| import 的 `RandomPolynomial` 已不存在 | `bi_rrt.py` | 無法執行 |

## 結果

起點、終點與機器人參數同論文，所有軌跡都由同一個獨立驗證器重播。完整表格在 `benchmarks/results/summary.md`。

| 地圖 | 版本 | 有解 | 重播後有效 | 規劃時間 | 行走時間（中位數） | 轉向量 |
|---|---|---|---|---|---|---|
| cluttered | 舊版 | 8/10 | 0 | 466 s | 59.0 s | 21.0 rad |
| | 新版 Bi-RRT | 10/10 | 10 | 3.6 s | 56.1 s | 8.9 rad |
| | 新版 lattice | 1/1 | 1 | 1.5 s | 53.1 s | 4.5 rad |
| | 新版 thorough | 1/1 | 1 | 17.3 s | 52.3 s | 1.7 rad |
| narrow | 舊版 | 7/10 | 0 | 446 s | 60.0 s | 16.9 rad |
| | 新版 Bi-RRT | 10/10 | 10 | 4.5 s | 56.9 s | 5.5 rad |
| | 新版 lattice | 1/1 | 1 | 3.4 s | 57.0 s | 5.4 rad |
| | 新版 thorough | 1/1 | 1 | 34.4 s | 56.8 s | 4.5 rad |

- lattice 是確定性的，跑一次即可；舊版與 Bi-RRT 為 10 個 seed。舊版以 10 個行程平行執行、新版以 6 個，時間只適合看量級。
- 舊版「重播後有效」為 0 的原因是上表第一項；用它自己的積分器重播則幾乎沒有碰撞，所以畫出來的路徑是對的，錯的是對應的控制指令。
- 行走時間的下界（內切圓最短路徑 ÷ 最高速，加上起步損失）約為 50.0 s 與 53.5 s，新版最佳結果距下界 5–6%。
- 只用單一模式時，`cluttered_exact`、`narrow_exact`、`bend_90` 用 crab 無解，`corridor_*`、`dock` 用 tangential 無解；
  多模式全部可解，支持論文的主張。

![cluttered](docs/paper_cluttered.png)

## 已知限制

- `bend_80`（1.0 × 0.6 m 的機器人過 0.8 m 寬直角彎）找不到解。幾何上約有 3 cm 餘裕，目前的 primitive 格點太粗。
- `dock`（側向停進車格）搜尋約需 10 s，時間花在目標附近的窮舉。
- 最佳化只保證局部最佳；路線由前端決定，`thorough` 可以緩解。
- 純運動學、靜態障礙、開迴路；沒有追蹤控制器。

## 引用

如果這份程式碼或方法對你的研究有幫助，請引用：

```bibtex
@article{chen2024path,
  title={A path planner enabling second-order continuity across multiple motion modes of the generalized bicycle model},
  author={Chen, Yu-Lin and Huang, Yeh-Chih and Chan, Kuei-Yuan},
  journal={International Journal of Advanced Robotic Systems},
  volume={21},
  number={5},
  pages={17298806241277195},
  year={2024},
  publisher={SAGE Publications, Sage UK: London, England}
}
```

若使用 `gbm_planner/` 的重寫版，請一併註明本 repo 與使用的 commit，因為它與論文發表的方法不同。

## 授權

程式碼採用 [MIT License](LICENSE)。論文 PDF 不在此範圍：© The Author(s) 2024，以
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 授權散布。
