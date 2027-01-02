# NNSVS 仕様変更一覧 (本家との差分)

この文書は、もとの NNSVS からの仕様変更を一覧にしたものです。

- **比較元:** taroushirani/nnsvs の Wavehax 対応 fork (`d14e64e`)。fork より前の upstream (nnsvs/nnsvs 0.1.1) との差分は、末尾の節にまとめました。
- **比較先:** nnsvs repo の `dev` branch (`71bfbc9`) です。未 commit の変更はありません。
- **記号:**
  - ⚠ 出力や動作が変わる変更
  - ➕ 追加 (既存の動作は変わらない)
  - ➖ 削除
  - 🔧 内部の修正 (仕様は変わらない)

## 1. 動作・出力が変わる変更

|     | 変更                                                               | commit  | 影響                                                                                                                                                                                                 |
| --- | ------------------------------------------------------------------ | ------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ⚠   | SPSVS の入力 clip が実際に効くようにした                           | e92c881 | `gen.force_clip_input_features` が nnsvs 独自の `MinMaxScaler` を判定できず、clip されていなかった。修正後は学習範囲外の入力が clip されるため、合成結果が変わることがある (user 指示: 正常動作優先) |
| ⚠   | `pad_inference` が不要な pad をしない                              | e92c881 | 長さが `reduction_factor` で割り切れるときに余分な pad をしていた。推論結果がわずかに変わる                                                                                                          |
| ⚠   | `FFConvLSTM` / `ResSkipF0FFConvLSTM` が `bidirectional` 引数に従う | e92c881 | 従来は常に双方向だった。既定値は `True` のままなので、既存の config と checkpoint は同じ動作                                                                                                         |
| ⚠   | `segment_labels` が末尾の無音を落とさない                          | 7362406 | 末尾の無音を必ず 1 つの segment として出す。使用箇所は svs.py の分割合成だけで、学習データには影響しない                                                                                             |
| ⚠   | `fit_scaler` に `min_std` (標準偏差の下限) を追加                  | 6c2e186 | opt-in。既定は無効で、使うのは llsm だけ                                                                                                                                                             |
| ⚠   | 学習中の進捗表示 (PR #1 から移植) | af525ab, 6d2e944 | `nnsvs-train*` の log を `logging_redirect_tqdm` で tqdm 経由に出し、epoch bar は緑。diffusion の sampling bar は終了後に消える (`leave=False`)。`train_postfilter` は出力 shape 不一致を即 ValueError にする |
| ⚠   | timing 学習 (`train.py`) に early stopping を追加 | 73d5b82 | `train.early_stopping` (patience / min_delta / restore_best)。未記載や patience null・0 なら従来どおり。`restore_best: true` なら終了時に `latest.pth` を `best_loss.pth` で上書きする。DDP は rank 0 の判定に従う。recipe conf に `myconfig_earlystop` (myconfig を継承、patience 150) を追加し、nit-song070/dev-48k-llsm と `run_nucleus_timing.sh` の既定をこれにした。patience は StepLR の step_size より大きくする |
| ➕ | timing 学習 (`train.py`) で `ReduceLROnPlateau` を使えるようにした | (本 commit) | scheduler が `ReduceLROnPlateau` のときだけ epoch 末の dev loss で `step(dev_loss)` する。他は従来どおり `step()`。early stopping と併用可 (既定は変わらない) |
| ⚠   | acoustic 学習 (`train_acoustic.py`) に early stopping を追加 | 380d104 | timing と同じ仕様 (`train.early_stopping`、既定 `defaults.yaml` は無効)。監視値は dev の総合 loss (全 stream の特徴量 loss + `pitch_reg_weight` × pitch 正則化 loss の平均、`best_loss.pth` と同じ値)。終了時の checkpoint は停止 epoch 名になる。`EarlyStopping` に `from_config` / `sync` (DDP) / `finish` (restore と tensorboard 記録) を追加し、`train.py` も同じ helper を使う (動作は同じ)。recipe conf に `train_acoustic/train/myconfig_earlystop` (patience 30) と `test_earlystop` (nepochs 5、patience 1、min_delta 1.0 で epoch 2 に停止) を追加し、nit-song070/dev-48k-llsm と test-48k-llsm の `acoustic_train` をこれにした。`train_postfilter.py` は対象外 |
| ⚠   | wavehax 推論の F0 を無声区間で 0 にする | 71bfbc9 | `predict_waveform` の wavehax 分岐が連続 F0 を渡しており、学習 (`use_continuous_f0: false`、無声は 0) と食い違っていた。vuv < `vuv_threshold` を 0 にする。WORLD 特徴量でも同じで、**既存の wavehax checkpoint の合成結果が変わる** |
| ⚠   | llsm encode の eenv 比 (eenv_ampl/edc) を発散させない | 667eb14 | edc (矩形 2 周期) と eenv (blackman 4 周期) の窓の違いで、onset/offset や無音の有声フレームで edc≈0 となり比が最大 4e15 に発散し、`interp_unvoiced` で無声区間に広がっていた。edc ≤ 1e-12 は z=0、|z| は位相を保って `EENV_MAX_DEPTH` (1.5) に clip してから補間する。decode は従来どおり。**dev-48k-llsm は re-dump・scaler 再計算・再学習が必要** |
| ⚠   | llsm の hmc / phase の解析を、20 Hz 平滑化後の f0 (目標 lf0 と同じもの) で行う | 244903e | 従来は平滑化前の refined f0 で解析しており、往復で nhar 一致率が nit 71 % / ritsu 87 %、phase 誤差が最大 2.0 だった。揃えると一致率 100 %、phase 誤差 1e-16。mel LSD の悪化は +0.03 dB 以下。差の大きいフレームは f0 スパイクで、平滑化後の方が頑健 (`.temp/f0_align/gap_report.md`)。**re-dump が必要** |
| ⚠   | llsm `encode_phase` が全無声の発話で落ちない | b1a96ce, 7031547 | 倍音列のない psi (幅 0) で ValueError になっていた。位相 0 のまま返す。`encode` も vt の幅が 0 になるため、スペクトル長を NFFT から取る |
| ⚠   | no2 `finalize_lab.py`: acoustic の score label を音声の時間軸に揃える | (本 commit) | 従来は score と align を各自の先頭で 0 に揃えており、score の先頭休符が DTW 後の pau より長い segment (リツ Ver2 の seg0 49 個) で全ノートが 13-63 s 遅れ、他の segment も中央値 20 ms 早くずれていた。score も align の先頭 (= wav の切り出し位置) で shift し、先頭音素の開始を 0 にする (`util.shift_score`、先頭音素が音声より前に終わるときは従来どおり)。影響は `data/acoustic/label_phone_score` を使う nucleus_timing の学習・評価と synthesis.sh の score 入力。**no2 recipe は stage 0 からやり直し (nucleus_timing は再学習)** |
| ⚠   | no2 `finalize_lab.py`: `shift_score` が先頭音素のフォールバックに落ちる segment を警告し、timelag 学習データから除外 | (本 commit) | フォールバックでは score が自身の先頭に揃い lag が消えるため。acoustic / duration は従来どおり |
| ⚠   | llsm の stage 1 で `out_postfilter` を作らない | 4229818 | llsm の `out_postfilter` は `out_acoustic` と同じ内容で、postfilter も llsm 非対応のため未使用だった。`prepare_features.py` は llsm のとき `out_postfilter` を保存せず、次元の log 用に 1 曲目を再解析する処理も省く。`feature_generation.sh` は llsm のとき postfilter の scaler 計算と正規化を省く。`out_acoustic` の `-wave.npy` (wavehax の学習に必要) は従来どおり |
| ⚠   | llsm の F0 外れ値を、有声区間内の median で置換 | ada71f3, 83154a0 | refine_f0 と V/UV 決定の後、20 Hz LPF の前に、有声区間ごとに窓 7 frame の median (端は窓を縮める、7 frame 未満の区間は対象外) から 100 cent を超えて外れた frame だけを median に置換する。他の frame は不変。`f0_outlier_win` / `f0_outlier_cent` で設定 (class 既定は無効、recipe の yaml は 7 / 100)。**re-dump が必要** |
| ⚠   | llsm の V/UV を harvest と llsm の HNR (0-4 kHz) で判定する | ada71f3, 83154a0 | 有声 = harvest で有声 かつ HNR >= `vuv_hnr_threshold`。ラベルの音素が大文字母音 (A I U E O) の frame は強制的に無声。閾値は `auto` (既定) / dB / `null` (harvest のみ)。`auto` は `nnsvs-fit-llsm-vuv` が train 発話で母音 (a i u e o N) 中心部 (同一音素の連続区間から両端 3 frame を除く) の有声 frame の HNR の 0.5 percentile (`vuv_auto_percentile: 99.5`) として求め、`<dump_org_dir>/llsm_fit.json` に各音素群の有声率とともに保存する。stage 1 の `feature_generation.sh` が dump の前に実行する。**re-dump が必要** |
| ⚠   | llsm の F0 探索範囲の margin を train データから求める | ada71f3, 83154a0 | 従来は発話ごとに最低音 -6 半音〜最高音 +2 半音で固定。`f0_range_margin: auto` (recipe の既定) は `nnsvs-fit-llsm-vuv` が最低音 -12 〜 最高音 +12 半音の広い範囲で harvest を回し、有声 frame の F0 とその frame の音高の差 (半音) の 1 / 99 percentile (`f0_margin_percentile` で変更可) に 1 半音を足して切り上げた値を使う。`[lo, hi]` で固定も可、class 既定は (6, 2)。nit では [9, 4]。0.1 / 99.9 だと広い範囲の octave 誤りが裾に出て [14, 10] と大きくなるため (`llsm_fit.json` に percentile を記録)。**re-dump が必要** |
| ⚠   | nit-song070 の dev-48k-llsm / test-48k-llsm で、stage 0 の最後にラベル境界補正と llsm の fit を行う | 886e938 | `config.yaml` の `refine_label_boundary: true` (既定)。`recipes/_common/spsvs/refine_label_boundary.sh` が `nnsvs-refine-label-boundary --in-place` で `data/acoustic/label_phone_align` を補正し、`data/duration`・`data/timelag` の `label_phone_align` に同じ移動を反映する (元は各 `*_orig`、レポートは `data/refine_label_boundary.{json,txt}`)。F0 margin と V/UV 閾値は補正前ラベルで 1 回 fit して `data/llsm_fit.json` に保存し、stage 1 の `feature_generation.sh` はこれがあれば `nnsvs-fit-llsm-vuv` を実行せず複製する (無ければ従来どおり)。fit は全曲 (dev/eval 含む) が対象。`refine_label_boundary_dry_run` / `_f0_scan_method` / `_num_workers` で変更可。**ラベルが変わるので re-dump と再学習が必要** |
| ⚠   | llsm の recipe 設定の `vuv_threshold_method` を `vowel_fric_err` にした | 886e938 | `recipes/_common/conf/jp_dev_48k_nodyn` の llsm yaml 2 つと `nnsvs/bin/conf` の `nnsvs_contrib_llsm_48k.yaml`。ラベル補正と同じ閾値。**re-dump が必要** |
| ➕  | llsm の V/UV で、有声音素の中だけ別の HNR 閾値を使う | (本 commit) | `acoustic.vuv_voiced_phone_hnr_threshold` (dB、既定 `null` = 従来どおり)。ラベルが母音・有声子音の frame では `vuv_hnr_threshold` との低いほうを使う。通常の閾値では n m r y w g b d z j の一部が無声になり、雑音として合成されていた (試聴 6 問とも 0 dB が良い)。`vuv_voiced_phone_f0_cent` (既定 0 = 無効) は、それで有声になった frame の F0 が、他の有声 frame の補間値から指定 cent を超えて外れたときに補間値へ置き換える。使うなら **re-dump が必要** |
| 🔧  | llsm の `encode` が、完全な無音 (振幅 0) の有声 frame で NaN を出さない | (本 commit) | vt が -inf の frame の hmc を、前後の有効な frame から補間する。従来は `prepare_features` が有限値の検査で止まった。それ以外の frame の値は変わらない |
| ➕  | llsm の F0 の取りこぼしを別の抽出器で補う | (本 commit) | `acoustic.f0_dropout_extractor` (既定 `null`、例 `dio`)。母音・有声子音で `f0_extractor` が F0 を出さない frame だけに使い、HNR を測り直して V/UV を決める。harvest は、はっきりした長い母音を 0.3 秒以上取りこぼすことがある (多歌手 109 曲の例で、波形の一致度 0.34 → 0.93 以上)。使うなら **re-dump が必要** |
| ⚠   | acoustic 学習の dev を 2 epoch ごとにした (`train.dev_epoch_interval`) | (this commit) | `defaults.yaml` の既定は 2 (キーのない config は従来どおり毎 epoch)。1 で毎 epoch。最初・最後・保存・`eval_epoch_interval` の epoch では必ず dev を行う (schedule-free の平均重みへの切り替えと BatchNorm の統計の取り直しが dev の始めにあるため)。学習される重みは変わらない。best_loss.pth の候補は減る。early stopping の `patience` は従来どおり epoch 数で数える。学習時間の短縮 (llsm + diffusion の実測からの計算値): 2 で 3.5 %、3 で 4.7 %、5 で 5.6 %、10 で 6.3 % |
| ⚠   | acoustic 学習の高速化 `train.prefetch_batches` / `compile_diffnet` / `async_checkpoint` / `async_eval` / `empty_cuda_cache` | (this commit) | `defaults.yaml` では既定でオン (キーのない config ではオフ)。llsm + diffusion の model で 1 step 0.51 → 0.39 秒、1 epoch 34.8 → 25.3 秒 (RTX 4070 Ti SUPER、`NNSVS_UNPACKED_RNN=1`)。mini-batch の先読み (2 個)、`DiffNet` の channels_last と `torch.compile` (重みの名前は変わらない。最初の epoch だけ約 30 秒遅い。CUDA のみ。Triton のない環境 (Windows など) では channels_last だけを使う)、checkpoint の書き込みの別 thread 化、llsm の評価の CPU 計算の別 process 化、phase ごとの GPU memory の cache の解放 (WSL)。結果は丸め誤差の範囲で同じ。BatchNorm の統計の取り直しでは DiffNet の計算を省く |

## 2. 追加機能

|     | 変更                                               | commit           | 内容                                                                                                                                                                                                                                                                                                                          |
| --- | -------------------------------------------------- | ---------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ➕  | schedulefree optimizer に対応                      | 59f494d          | `nnsvs.optimizers` が torch.optim と schedulefree を公開する。学習の各 phase で `optimizer.train()` / `eval()` を自動で切り替える。`schedulefree` を必須依存に追加した。oatsu-gh/nnsvs@enunu-python312 からの移植                                                                                                             |
| ➕  | wavehax の `checkpoints/` 配置に対応               | 527d712          | `load_vocoder` と `synthesis.sh` が、upstream wavehax の `<expdir>/checkpoints/` も探す                                                                                                                                                                                                                                       |
| ➕  | 音響特徴量 `feature_type: llsm` (libllsm2)         | 6c2e186          | stream は `[hmc 60 \| lf0 1 \| vuv 1 \| src 215]`。src は Rd、位相 (cos/sin、64 倍音)、雑音 PSD、PSDRES、eenv。合成時の VT は H − LF(Rd) − lip で求める。追加したもの: `nnsvs/llsm.py`、`LLSMAcousticSource`、gen/svs/train_util/bin の llsm 分岐、synthesis 設定 `llsm_gv`、`utils/eval_llsm_phase.py` (位相・PSDRES の指標) |
| ➕  | 依存の extra `llsm`                                | 6c2e186          | `pip install nnsvs[llsm]` で pyllsm2 が入る。**pyllsm2 は GPL-3 なので optional にした**                                                                                                                                                                                                                                      |
| ➕  | recipe `nit-song070/test-48k-llsm`、`dev-48k-llsm` | 6c2e186, 64153a6 | llsm 用。`dev-48k-llsm` は AR-F0 multistream で、postfilter はない                                                                                                                                                                                                                                                            |
| ➕  | 学習時の評価で llsm の指標を記録                   | 6c2e186          | `eval_llsm_model` が位相と PSDRES の指標を出す                                                                                                                                                                                                                                                                                |
| ➕  | `nnsvs-fit-llsm-vuv` (`nnsvs/bin/fit_llsm_vuv.py`) | ada71f3, 0cbebfa | `prepare_features` と同じ config を取り、train 発話から llsm の V/UV 閾値と F0 margin を求めて `acoustic.llsm_fit_json` に保存する。どちらも `auto` でなければ何もしない。有声の母音が無い場合は harvest のみ / 既定 margin (6, 2) に戻す |
| ➕  | `vuv_threshold_method: vowel_pct \| vowel_fric_err` (`nnsvs-fit-llsm-vuv`) | e472b4c, 886e938 | opt-in (class 既定 `vowel_pct`、llsm recipe yaml は `vowel_fric_err`)。`vowel_fric_err` (旧名 `fric_eer`、別名として受け付ける。json のキーも新名) は母音中心部 (harvest 有声) と、摩擦・破擦 (s sh ts ch) 各区間の 50〜90% の全 frame (harvest 無声も含む) の balanced error が最小になる HNR 閾値。候補は全 unique 値 (多ければ 0.05 dB 格子) で、有声 = HNR >= 閾値の判定に揃えた厳密な最小。無声群が 200 frame 未満なら `vowel_pct` に戻して警告。`llsm_fit.json` に method、両方式の閾値と各群の有声率を記録 |
| ➕  | `nnsvs-refine-label-boundary` (`nnsvs/label_refine.py`, `nnsvs/bin/refine_label_boundary.py`) | ffdf59d, b51b1ed, 886e938 | 学習前のラベル境界補正。母音→無声子音 / 無声子音→母音 / pau→母音 の境界を llsm HNR (`hnr_w4k`) の有声・無声の切替点 (2 frame 持続、3 frame 以下の穴は埋める) に寄せる。pau→母音 は有声化かつエネルギー 6 dB 上昇点 (息は pau 側)。発話単位の DP で全境界を元ラベル基準で同時決定 (スコア = 最近傍の切替点までの距離、探索 ±200 ms、順序保持・各音素 >= 1 frame・>= 元長 × 0.3・子音と pau は元長の 2 倍未満)。F0 と閾値は補正前ラベルで DB に 1 回 fit: 1 回目 = 曲の楽譜音域 ±12 半音で F0 scan (`--f0-scan-method harvest\|dio`) → margin、2 回目 = その margin で harvest → HNR と閾値 (`llsm.fit_vuv_params`、vowel_fric_err) → 補正。`--fit-json` に `llsm_fit_json` 形式で保存できる。ノート (`/E:`) の無い曲は 70〜1200 Hz。worker 数は空きメモリで制限 (1 曲 3 GB 見積もり)。V→pau は `--refine-v-pau` (user の聴感で不採用、既定 off、候補は `v_pau_switches`)。`--out-dir` 省略か `--dry-run` で dry-run。`--in-place` (元は `<dir>_orig`)、`--sync-dir` (同じ stem・時刻の別ラベルに同じ移動を反映)、`--acoustic-config` (prepare_features の acoustic yaml から percentile・method・correct_vuv などを読む) は recipe 用。移動しない境界の時刻はそのまま |
| 🔧  | `nnsvs-fit-llsm-vuv` の fit 本体を `llsm.fit_vuv_params` に移した | b51b1ed | ラベル補正と共通化。結果は従来と同じ |
| ➕  | llsm の PSDRES 揺らぎ統計 (`psdres_stats`)         | 43eafb1          | opt-in (既定 false で従来と同じ)。src に帯域ごとの log std と AR(2) 反射係数 (18 次元) を追加し、合成時に AR(2) 過程で揺らぎを sampling して予測 PSDRES に加える (`seed` 指定可)。解析合成 (`anasyn`) と参照の decode では sampling しない                                                                                    |
| ➕  | phoneme embedding の `in_ph_start_idx` / `in_ph_end_idx` を hed から自動算出・検査 | 8d1fe11 | `embed_dim` 非 null の model で、学習開始時 (instantiate 前) に `data.question_path` の hed から current phoneme の one-hot 区間 (`C-Phone_` で単一音素の QS の連続区間、end は最後の index + 1) を求める。config が未記載または null なら算出値を埋め込み、exp の `model.yaml` に数値で保存する。数値が一致すれば info、不一致なら漏れる/余分な QS を示して error で停止する。one-hot の和が 1 でない frame の割合も警告する。推論時は `model.yaml` の数値をそのまま使う (従来と同じ)。recipe の train_{acoustic,duration,timelag}.sh が `++data.question_path` を渡す。実装は `nnsvs/phoneme_embedding.py` |
| ➕  | `synthesis.float_on_clip` (PR #1 から移植) | 479139f, 8ee0256 | 既定 true (8ee0256 で opt-in から変更。false で従来どおり)。peak が (1, 10] の波形を int16 に cast せず float32 の wav で書く (従来の cast ではほぼ無音になる) |
| ➕  | parametrized weight_norm の uSFGAN checkpoint を読める | 2b0bc21 | `load_vocoder` が `parametrizations.weight.original0/1` を `weight_g/v` に変換する |
| ➕  | Windows で `prepare_voc_features` が symlink の代わりに copy する | d572cd0 | symlink に管理者権限が要るため |
| ➕  | `AdamCScheduleFreePlusPaper` optimizer | 486502f | PyPI の schedulefree 1.4.1 にないため `nnsvs/adamc_schedulefree_plus_paper.py` に同梱。`step_func(loss)` が要るので trainer は `optimizer_step()` を呼び、train/eval 切替は `train()` を持つ全 optimizer に適用 |
| ➕  | timelag/duration の `test_earlystop` train config | 86dbd98 | `test-48k-llsm` が使う |
| ➕  | `GaussianDiffusion(clip_x0=...)` | (本 commit) | sampling 時の x0 推定の clamp 範囲 (正規化空間 = 特徴量 / `norm_scale`)。既定 1.0 で従来と同じ。norm_scale 10 では ±10σ しか効かず、llsm src (233 次元) の diffusion が発散して雑音 PSD が過大になり波形がクリップしたため、`bap_model` に `clip_x0: 0.4` (±4σ) を指定すると既存 checkpoint のまま抑えられる |
| ➕  | timing 用 train config `myconfig_earlystop_1000ep` と recipe の stage 15 (nucleus_timing) | (this commit) | timelag/duration/nucleus_timing の `train` conf に nepochs 1000 + early stopping (patience 150) を追加。timelag/duration は StepLR step_size 200 (myconfig の 20 だと lr が早期に ~0 で underfit)。nit-song070/dev-48k-llsm の `timelag_train` / `duration_train` はこれに変更。`run_common_steps_dev.sh` に stage 15 (`run_nucleus_timing.sh`) を追加。`--stage 15` か config の `nucleus_timing: true` のときだけ実行し、通常の stage 範囲では走らない |
| 🔧  | nit-song070 / namine_ritsu_utagoe_db の dev-48k-llsm timelag を `timelag_vp_mdn_h128_l5` + `myconfig_earlystop_1000ep` (Adam 1e-3、wd なし、dropout 0.3、NLL early stopping) に戻した | (this commit) | 2x2 比較 (ES nll/rmse × dropout 0.3/0.5、lr 新旧) で CV 母音 MAE は nit が旧 25.5 / 新系 28.5-33.8、リツが旧 20.2 / 新系 19.0-19.8。nit のみ旧が最良で悪化が大きいため、両 DB で最悪でも旧以下の旧設定を採用。 |
| 🔧  | UST 系 recipe の `align_lab.py` が fastdtw の不具合 (issue 46) で止まらない | (this commit) | `no2/utils/dtw_compat.py` を追加。fastdtw が自己 check に失敗する環境 (fastdtw 0.3.4 + 新しい numpy 等) では、`librosa.sequence.dtw` (厳密な DTW、cost は絶対値差、path は昇順) に切り替えて警告を出す (純 Python 版も同じ不具合)。正常な環境の挙動は変わらない |
| ➕  | `namine_ritsu_utagoe_db/dev-48k-llsm` recipe (llsm) | (this commit) | dev-48k-world を元に llsm 化。stage 0 末尾にラベル補正と llsm_fit.json の one-time fit を追加 (nit-song070/dev-48k-llsm と同じ) |
| ➕  | llsm 特徴量を wavehax vocoder で合成できる | 71bfbc9 | aux は `[hmc, src]` (275、`psdres_stats` なら 293)。`utils/nnsvs2wavehax.py --feature_type llsm`、`prepare_voc_features.sh` / `scaler_joblib2npy_voc.py` の llsm 対応、config `train_wavehax/{data/nnsvs_llsm_sr48k(_test), generator/nnsvs_llsm(_psdres_stats)_wavehax_sr48k}`、synthesis 設定 `llsm_gv_wavehax` を追加。SPSVS の `vocoder_type=auto` は vocoder が Wavehax なら wavehax、なければ llsm |
| ➕  | `offset_correction_mode: segment \| keep_global_median \| none` (no2 `finalize_lab.py`、nit-song070 `data_prep.py --offset-correction-mode`) | (this commit) | timelag 学習用の score offset 補正。既定 `segment` は従来どおり。`keep_global_median` は DB 全 segment の offset 中央値を残し、残差のみ補正 (歌手の系統的な先行を timelag 目標に残す)。外れ値除外は全モード共通。dev-48k-llsm の 2 recipe は `keep_global_median` |
| 🔧  | `offset_correction_mode` を no2 の全 recipe の config に明記 | (this commit) | 従来 config に書かれていなかった 12 個は `segment` (動作は同じ)、`dev-48k-llsm` は `keep_global_median` のまま。config にないときは警告して `segment`、知らない値はエラーで止める (従来は書き間違いが `segment` 扱いになった) |
| ➕  | timelag model `timelag_vp_mdn_h128_l5` | (this commit) | VP-MDN hidden 128 × 5 層、kernel 5、dropout 0.3。dev-48k-llsm の 2 recipe が使う |
| ➕  | `prepare_features` の `gb_per_worker`、pool を 1 つに | 222766a | 既定 null で従来と同じ worker 数。指定すると `max_workers` を空きメモリ / `gb_per_worker` で制限する (llsm は 1 worker 約 0.8 GB、24 core 機で 21 GB 使い OOM した)。timelag / duration / acoustic を 1 つの process pool で処理する (pool 起動 3 回 → 1 回、出力は同じ) |
| ➕  | acoustic 学習の中断からの再開 `train.resume.continue_training` | (this commit) | 既定 false で従来と同じ (resume は epoch 1 から)。true (`load_optimizer: true` が必要) で checkpoint の epoch の次から続ける。`save_checkpoint(train_state=...)` が acoustic の checkpoint に epoch・次の step・AMP の grad scaler・乱数状態 (python/numpy/torch/cuda)・mini-batch の順序 (`ShuffleBatchSampler` は毎 epoch その場で shuffle する) を加え、再開時に戻す (CPU の小規模試験で中断なしと重みが完全一致。追加 key は tensor と基本型だけなので `weights_only=True` でも読める)。これらを持たない旧 checkpoint は `resume.epoch` / `resume.train_iter` を指定する (乱数・batch 順序・scaler は戻らない)。best_loss.pth は scheduler の step 前に保存されるので、再開時に scheduler を epoch まで進める |
| 🔧  | acoustic 学習の dev の記録から、diffusion の stream の `ObjEval_*` を除いた | (this commit) | 学習の step は diffusion の stream で予測 noise を返すため、特徴量との比較に意味がなかった |
| ➕  | acoustic 学習の `train.bn_recalibration_batches` / `dev_seed` / `checkpoint_step_interval` | (this commit) | すべて opt-in で既定は従来と同じ。`bn_recalibration_batches: all` は dev の前に、学習データ全体で BatchNorm の running 統計を取り直す (dev loss、checkpoint、合成のすべてに効く)。schedule-free optimizer は学習用の重みで統計を集めるが平均重みを保存するため、学習が進むほど統計がずれて F0 が劣化していた。学習される重みは変わらない。`all` はデータを読み直すので余分な RAM を使わず、学習の乱数と mini-batch の順番も変えない。数を指定するとその epoch の最初の mini-batch だけを使う (速いが、どの batch に当たるかで声と息の大きさが変わる)。BatchNorm のない model では何もしない。`dev_seed` は dev の拡散 step・noise を固定して epoch 間の loss を比較可能にする。`checkpoint_step_interval` は保存間隔を step で指定する (epoch に丸めて `checkpoint_epoch_interval` を上書き)。`tests/test_bn_recalibration.py` |
| ➕  | ラベル補正の `harvest_chunk` と曲単位 F0・HNR cache、llsm の `llsm_cache_dir` | 9ebca71, 0278acb | 既定 off (`harvest_chunk: none`、cache なし) で従来と同じ。`nnsvs-refine-label-boundary --harvest-chunk scan\|all` は harvest を 30 s ずつ (前後 1 s の文脈付き) 計算する (曲全体の harvest は長い曲ほど遅く、5 分の曲で 3.7 GB 使う)。`scan` は 1 回目 (margin fit) だけ、`all` は 2 回目も。wav は 1 回だけ読み (2 回目は 1 回目の resample 結果を disk 経由で使う)、frame energy は 30 s ずつ計算する (FFT 畳み込みと 1e-5 dB 以内)。`--cache-dir` は 2 回目の F0 (correct_vuv 前) と HNR を曲ごとに npz で保存する。`LLSMAcousticSource(cache_dir=...)` / acoustic yaml の `llsm_cache_dir` は `<utt>.npz` (発話の範囲に切り出したもの) があれば harvest と HNR を計算し直さずに使う (F0 設定が同じときだけ。足りない末尾は無声)。recipe は未対応 (etk が使う)。**cache を使うと特徴量が少し変わる (V/UV 不一致 0.2-0.4 %) ので、切り替えたら re-dump が必要** |
| ➕  | llsm の src を推論時に時間方向 low-pass する後処理 (`src_smoothing_cutoff`) | (本 commit) | opt-in (既定 `None` で従来と同じ)。`postprocess_acoustic` / `SPSVS.postprocess_acoustic` / `SPSVS.svs` / `NEUTRINO.predict_acoustic` の引数。src 全次元に Butterworth 5 次の low-pass (Hz 指定、10 推奨) をかける。diffusion が src にフレームごとの白色ジッタを出し、水中のような雑音になるのを抑える (有声 HNR 14→31 dB を確認)。`trajectory_smoothing` とは独立 |
| ➕  | `src_smoothing_cutoff` を config から既定で効かせる | (本 commit) | `SPSVS` は引数 None のとき model の `config.yaml` の `src_smoothing_cutoff` を使い、`nnsvs-synthesis` は `synthesis.src_smoothing_cutoff` を使う。キーが無ければ従来どおり無効。0 以下で明示的に無効化 |
| ➕  | `post_filter_type` を model の config から既定で効かせる | (本 commit) | `SPSVS.svs` / `postprocess_acoustic` の `post_filter_type` の既定を `None` にし、model の `config.yaml` の `post_filter_type` を使う。キーが無ければ従来どおり `gv`。diffusion の acoustic model は分散が縮まないため、GV を掛けると不自然になる (試聴で `none` が明確に良い) |
| ➕  | `nnsvs/soft_vuv.py`: 二値の V/UV の代わりに 0〜1 の有声度を使う llsm 特徴量 | (本 commit) | harvest と FCPE の F0 を波形の周期性で選び、連続 F0 と有声度 v (vuv の列) を出す。既存の処理からは呼ばれない (FCPE は `torchfcpe` が必要) |
| ➕  | wavehax の `SoftVoicingWavehaxGenerator` に有声度と連続 F0 を渡す | (本 commit) | このボコーダーのときだけ、vuv を 0/1 にせず最後の条件に加え、無声の frame の F0 も補間せず予測のまま使う。ほかのボコーダーでは従来と同じ |
| 🔧  | acoustic 学習の検証で逆伝播用の途中結果を保存しない | (本 commit) | 検証の step が前のバッチの分も抱えたまま次を計算し、GPU メモリを学習時の約 2 倍使っていた。誤差の値は変わらない |
| 🔧  | `import nnsvs` だけでは PyTorch を読み込まない | (本 commit) | `nnsvs.util` を最初に使うときに読み込む。`nnsvs.llsm` だけを使う kuresampler2 の起動とメモリを軽くするため |

## 3. 削除

|     | 変更                                                    | commit           | 理由・代替                                                                                                                                                                                                                                                                                                 |
| --- | ------------------------------------------------------- | ---------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| ➖  | `nnsvs-generate` (`bin/generate.py` と `conf/generate`) | e59ecbb          | 削除済みの `NpyFileSource` に依存していて壊れており、どの recipe も使っていなかった。代わりに `nnsvs-synthesis` と `nnsvs-gen-static-features` を使う                                                                                                                                                      |
| ➖  | repo 内の symlink の廃止 (撤回済み)                     | e0ad236, 8123815 | e0ad236 で実体のコピーに置き換えたが、8123815 で symlink に戻した。**Windows では Developer Mode を有効にし、`git config core.symlinks true` を設定してから clone / checkout すること** (既存 clone は設定後に `git checkout -- .` し直す)。`tests/test_symlinks.py` が切れた symlink がないことを検査する |

## 4. バグ修正 (本来の仕様どおりに直したもの)

すべて e92c881 で、回帰テストは `tests/test_bug_regressions.py` と `tests/test_model_bug_fixes.py` にあります。

- **postfilter:**
  - `MultistreamPostFilter` の 5 stream 分岐で `vib` が未定義だった。
  - `MultistreamConv2dPostFilter` に `inference` がなかった。
- **uSFGAN:** generator の既定値の key 名が間違っていた (正しくは `conv_layers`)。
- **diffsinger:**
  - `PitchExtractorWrapper` が存在しない属性を参照していた。
  - `Swish` の backward に誤りがあった。
- **bin:**
  - `prepare_static_features` の戻り値の unpack が間違っていた。
  - `gen_static_features` の MDN 関数の呼び出しで引数が足りなかった。
  - `train_postfilter` で、vocoder を読むときの引数が足りず、adversarial loss の mask が `D_real_` を参照していた (正しくは `D_fake_`)。
- **DP/DDP:** 学習時に `has_residual_lf0_prediction` などで AttributeError が出ていた。
- **svs.py:** `config.yaml` の存在チェックが常に真になっていた。
- **その他:**
  - `check_resf0_config` の警告の書式が間違っていた。
  - `opencpop2nnsvs` で `utt_id` が未定義だった。
  - NEUTRINO 互換の `run_api` のエラー処理を直した。
  - test recipe の config 名を直した。
- **checkpoint の読込 (2b0bc21):** schedulefree の optimizer state を含む checkpoint を、学習の resume と `gen_static_features` が torch>=2.6 で読めなかった (`weights_only=False` にした)。synthesis と `clean_checkpoint_state` も同様 (605ae0f)。

## 5. 環境・互換性 (仕様は変わらない)

|     | 変更                                                                                                                   | commit                             |
| --- | ---------------------------------------------------------------------------------------------------------------------- | ---------------------------------- |
| 🔧  | Python 3.15 で動作するようにした                                                                                       | b6305dc–527d712                    |
| 🔧  | ruff 設定を追加 (88 桁、ダブルクォート、D 系は無視) し、全関数に型注釈を付けた。ruff と ty の違反は 0 件               | b6305dc, de60fb7, a1646ec, 527d712 |
| 🔧  | `torch.cuda.amp` を `torch.amp` に置き換えた。`librosa.resample` は keyword 引数で呼ぶようにした                       | 527d712                            |
| 🔧  | Python 3.14 以降の forkserver で、`Dataset` のキャッシュ (`allow_cache: true` 時) が pickle できなかった問題を修正した | 4180f03                            |
| 🔧  | Python 3.12 / 3.13 で動くように戻した | (this commit) | 3.14 以降でしか動かない書き方が 5 か所にあり、Python 3.12 (etk の Windows 配布版) では `train_acoustic` などが import で止まっていた。ruff・ty の対象を 3.12 にし、CI の pytest を 3.12 と 3.14 で実行する |
| 🔧  | recipe の生成物 (`dump_wavehax/`、`train.log`) を .gitignore に追加し、履歴からも削除した                              | 65e28db                            |
| 🔧  | GitHub Actions を ruff / ty / pytest の 1 本 (uv) に作り直した。pysen・typos・recipe test・旧 OS/Python matrix は廃止 | (this)                             |

## 6. タイミングモデル `nucleus_timing` (➕)

commit: fe4a832, e86c214, caee39a, fb96761, 77e2420, 737ecfa, 824d6c7。

既存の timelag と duration は残したまま、config で切り替えられる新しい方式として追加しました。synthesis で `nucleus_timing` を指定すると timelag + duration の代わりに使います。recipe に `run_nucleus_timing.sh` と train config があります。

- **基準の変更:**
  - 従来: ノート頭の音素 (多くは子音) の始まりを予測していた。
  - 新方式: 母音の始まり (CV 境界) を、楽譜のノート開始からのずれとして予測する。
- **1 つのモデルに統合:** timelag と duration の 2 つを、音素単位の 1 つのモデル (既定は Laplace 回帰) にまとめる。音素の役割ごとに予測する量を変える。
  - 子音: 長さの log (既定。`--linear_consonant` で長さそのもの)
  - 母音 (音節の中心): ノート開始からのずれ
  - 母音の後に続く音素: ノートの残り時間に対する割合
- **比率による長さの調整 (rescale) をやめる:** 境界は予測値から直接決まる。
- **曲ごとのずれの補正:** 母音の始まりのずれの曲ごとの中央値で、録音と楽譜のずれだけを除く。子音を拍より前に出す歌い方は残る。
- **子音の食い込みの上限 r:** 子音が前のノートを食う割合を r 以下に制限する。r は学習データから決める。
- **推論時に拍へ寄せる調整:** 出力を μ·τ²/(τ²+σ²) にする。σ はモデルが出す予測の不確かさ (Laplace は √2·b、MDN は σ)。τ で強さを変えられ、既定は無効。学習時の loss にはペナルティを足さない。
- **MDN の点推定を混合分布の中央値に変更:** 従来は重みが最大の成分の μ を使っていた。母音始まりのノートのように、0 ms に集中して片側に裾がある分布では、裾の成分を選んでずれていた。`point` で `top` / `median` / `mean` を選べる (既定 `median`)。
- **2 段目の前後関係モデル (既定 off):** ノート単位の小さい双方向 GRU。1 段目の出力 (μ, σ) とノートの並びから、母音の始まりの補正量を予測する。1 段目は固定で、その残差を学習する。過補正を防ぐため、出力 0 から始め、補正量に上限を設け、dev で早期停止する。評価では効果がほぼなかった (±0.1 ms)。
- **出力分布 (既定 Laplace):** Laplace 回帰 (train の `feats_criterion: laplace`、μ と log b を出力) を既定にした。旧既定の MDN (`nucleus_timing_vp_mdn`) と L1 回帰も使える。精度は 3 方式で同等 (差は seed による揺れの範囲内) で、Laplace は過学習しにくく単純。
- **子音長を log で予測 (既定):** 子音長の分布は log で左右対称になり、単峰の Laplace に合う。負の長さも出ない。精度は線形と同等。`role_stats` の `log_consonant` で推論側が自動で切り替わるため、旧 dump で学習したモデルもそのまま使える。
- **SPSVS / pack 対応:** packed model の `nucleus_timing/` (`model.pth`, `model.yaml`, scaler joblib, role_stats json, 任意で `refine/model.pth`) と `config.yaml` の `nucleus_timing:` (`dir`, `checkpoint`, `tau`, `point`, `refine`, `max_consonant_ratio`) で使う。`pack_model.sh` は recipe の `nucleus_timing: true` のとき上記を追加する (`nucleus_timing_tau` / `nucleus_timing_point` も反映)。`SPSVS(model_dir, timing_model=None)` の `timing_model` は `"nucleus"` / `"timelag_duration"` で、None なら config に `nucleus_timing` があるとき nucleus、なければ従来の timelag + duration。`predict_timing` / `svs` の出力形式は同じ。`predict_nucleus_timing` メソッドを追加。timelag / duration を含まない packed model も nucleus なら読める。既存の packed model の動作は変わらない。
- **後回しにしたもの:** ENUNU への対応。

## 7. 変更していない既知の問題

- **`recipes/_common/db/nit-song070/data_prep.py` の全体のずれ補正:** 曲ごとに、ノート頭の音素の始まりの平均 (平均 −45 ms) だけ楽譜をずらしている。この補正が子音を拍より前に出す傾向を消すため、timelag は子音を前に出すことを学習しない。
- **同じファイルの除外判定:** ずれを `np.abs` で絶対値にしてから (−20, 19) の範囲と比べているため、実際には「±20 フレームを超えるずれのノートを除外」として動いている。
- **recipe 既定の duration の学習量:** `dev-48k-*` の既定 (100 epoch、StepLR 20) は、nit-song070 (25 曲、4 step/epoch) では学習不足になる。
- **uSFGAN の `ResidualBlocks` と pe.py の `ConvBlock`:** 原典と同じ実装なので、変更していない。

## 付録: fork (taroushirani/nnsvs) が upstream 0.1.1 から加えていた変更

- `fe901db`: Python 3.13 に対応した。
  - hydra-core を 1.3 系に更新した。
  - `setuptools<81` に固定した。
  - `pkg_resources` を使わないようにした。
- `c66bc7f`: NumPy 2.0 と matplotlib の非互換を直した。matplotlib の固定は外した。
- `2206ba4`, `b779644`, `275b791`: Wavehax vocoder に対応した (学習と推論)。
