# CrystalLM コードベース整合性・要件監査レポート

対象ファイル（[agent_core.py](file:///c:/anch/agent_core.py), [tools.py](file:///c:/anch/tools.py), [main.py](file:///c:/anch/main.py), [index.html](file:///c:/anch/static/index.html), [config.json](file:///c:/anch/config.json)）の全行を精査しました。

---

## 監査サマリー（6観点の判定）

| 監査観点 | 判定 | 主な状況 |
|---|---|---|
| 1. 未定義参照・引数不一致 (`NameError` / `AttributeError`) | **対応済（全項目完了）** | `STATE_TOOL_EXEC` を `STATE_EXECUTE_STEP` に修正済、`_record_session_forbidden` の引数順序と戻り値代入を修正済 |
| 2. `response_format` / 不要プリフィル残存 | **対応済（全項目完了）** | `response_format` (`json_schema`) なし。`_invoke_chat_once` と `_invoke_direct_burst_write` の `<think>...</think>` + `[WRITE_FILE:` プリフィルを完全撤去し用途別に分離済 |
| 3. パイプライン実行フロー・状態遷移・台帳更新 | **対応済（全項目完了）** | デッドコード約1,750行削除・`/ultrathink` 台帳同期/`90_archive/` 退避/隔離ワークスペース統合/継続会話文脈/plan非破壊保持/`LONGTHINK`連携に加え、JSON・コード抽出、`exit==0` ファイル生成進捗検知、`_create_chat_completion_resilient` 統合を修正済 |
| 4. D1-2B サーキットブレーカー・停滞検知 | **対応済（全項目完了）** | `tmpXXXXXX.py`・行番号正規化＋末尾例外行抽出、成功時 `goal_streak` リセット＆`stdout_streak` 厳格化、`PAUSED_FOR_USER` 停止、進捗時 `pivot_count` リセットに加え、`_build_action_stagnation_signature` のSTDOUT署名化・D1ルーター/監督 `max_tokens=2048` 化・`/fastthink` `finally` 隔離清掃を修正済 |
| 5. ファイル隔離・`trash_bin/`・パス解決 | **対応済（全項目完了）** | Phase 2 隔離ワークスペース統合に加え、`resolve_safe_path` 固定点 `while` ループ化・`trash_bin` 末尾判定強化・`_is_temp_isolated_artifact` 厳格化・`20_knowledge_base/` 昇格 `fact_*.md` 限定・ゴミ箱階層維持を修正済 |
| 6. フロントエンド ↔ バックエンド API/SSE 契約 | **対応済（全項目完了）** | UltraThinkギア/`last_commit` 保持、`@quant` 同定 & `skip_unload` & 空`load_plan` 失敗判定、`__NONE__` 保持、`sendMessage` 自動検出 `null` 送信、リロードバッジ巻き戻し削除、SSE重複/セッション判定強化、`direct_burst`・`/fastthink` `raw_output` 表示をすべて修正済 |

---

## 検出された問題一覧（優先度順）

### 重要度: 高（実行時クラッシュ・中核要件の不達）

- [x] **[重要度: 高] [agent_core.py](file:///c:/anch/agent_core.py#L6612) `_run_pipeline_turn`（修正済）** 【観点1・3】
  - **不具合・不整合の内容**: Phase 2 開始時に `self.state.harness_state = "ULTRATHINK_HIGH" if is_ultrathink else STATE_TOOL_EXEC` を代入していますが、定数 `STATE_TOOL_EXEC` はファイル内のどこにも定義されていません（[339-344行目](file:///c:/anch/agent_core.py#L339-L344) の定義は `STATE_INIT_PLAN`, `STATE_EXECUTE_STEP`, `STATE_FIX_ERROR`, `STATE_VERIFY_RESULT`, `STATE_REPLAN`, `STATE_FINAL_REPORT` のみ）。
  - **実行時に起きる症状**: `/normal` および `/longthink` モードで Phase 1 が `status="continue"` を返して Phase 2 へ進んだ瞬間、必ず `NameError: name 'STATE_TOOL_EXEC' is not defined` で異常終了します（1回もコード生成・実行まで到達できない）。
  - **推奨される修正方針**: `STATE_TOOL_EXEC` を定義済みの `STATE_EXECUTE_STEP` に置き換えるか、定数 `STATE_TOOL_EXEC = "TOOL_EXEC"` をモジュール先頭で定義してください。（`STATE_EXECUTE_STEP` へ置換済）

- [x] **[重要度: 高] [agent_core.py](file:///c:/anch/agent_core.py#L6817-L6819) `_run_pipeline_turn` / [agent_core.py](file:///c:/anch/agent_core.py#L4946-L4984) `_record_session_forbidden`（修正済）** 【観点1・4】
  - **不具合・不整合の内容**: `_record_session_forbidden` の定義シグネチャは `(self, session, action: str, work_log_path=None, tools_obj=None, max_items=12) -> list[str]` であるにもかかわらず、Phase 4 で `self._record_session_forbidden(session, work_log_path, forbidden_approaches, forbidden_action)` と引数順序・型を完全に誤って呼び出しています。また戻り値でローカルの `forbidden_approaches` リストも更新していません。
  - **実行時に起きる症状**: D1-2B ピボットが発動した瞬間、`action` に `work_log.md` のファイルパス文字列が誤保存された直後、`tools_obj` に渡された文字列 `forbidden_action` に対して [4972行目](file:///c:/anch/agent_core.py#L4972) で `tools_obj._append_work_log(...)` を呼び出し、`AttributeError: 'str' object has no attribute '_append_work_log'` で即クラッシュします。結果として禁止アプローチの保存・次ターン引き継ぎも破綻します。
  - **推奨される修正方針**: 呼び出しを `forbidden_approaches = self._record_session_forbidden(session, forbidden_action, work_log_path=work_log_path, tools_obj=tools)` に修正してください。（修正済）

- [x] **[重要度: 高] [agent_core.py](file:///c:/anch/agent_core.py#L6757-L6765) `_run_pipeline_turn`（修正済）** 【観点4】
  - **不具合・不整合の内容**: Phase 4 のエラー署名生成が `err_sig = re.sub(r"\s+", " ", stderr_text.strip())[:240]` となっており、`tools.run_python`（[tools.py](file:///c:/anch/tools.py#L602-L610)）が実行ごとに生成するランダム一時ファイル名（`tmpXXXXXXXX.py`）や行番号を正規化していません（旧ヘルパー `_build_action_stagnation_signature` の [3769行目](file:///c:/anch/agent_core.py#L3769)・[3808-3811行目](file:///c:/anch/agent_core.py#L3808-L3811) にあった正規化処理が抜け落ちています）。
  - **実行時に起きる症状**: Python の `Traceback` 先頭240文字には毎回異なる `File "...\tmpXXXXXXXX.py"` が含まれるため、`err_sig == prev_err_sig` が常に `False` になります。同一の例外（`ModuleNotFoundError`, `SyntaxError`, `ZeroDivisionError` 等）が何回連続しても `error_streak` が `2` に到達せず、2連続エラーによる D1-2B 介入が機能しません。
  - **推奨される修正方針**: `stderr_text` から `File "..."` と `line \d+` と `tmp[a-zA-Z0-9_]+\.py` を正規化し、Traceback の末尾例外行（`ValueError: ...` 等）を主キーとする署名生成へ変更してください。（`_normalize_pipeline_error_signature` で実装・適用済）

- [x] **[重要度: 高] [agent_core.py](file:///c:/anch/agent_core.py#L3386-L3493) `_invoke_chat_once` & [agent_core.py](file:///c:/anch/agent_core.py#L4687-L4723) `_invoke_direct_burst_write`（修正済）** 【観点2】
  - **不具合・不整合の内容**: `<think>\n思考完了。直ちにファイルを作成する。\n</think>\n[WRITE_FILE: ` および `<think>\n思考完了。直ちに結果を出力する。\n</think>\n` の assistant プリフィルが残存しています。特に `_call_thinking_json`（Phase 1 司令・Phase 4 D1-2B）も `_invoke_chat_once` を経由するため、思考トークン上限（3000）到達または反復中断が起きた際に次の衝突が発生します：
    1. [3408行目](file:///c:/anch/agent_core.py#L3408) が `"10_active_workspace" in ctx_head` を判定しており、`/ultrathink` の `NORTH_STAR.md`（[1432行目](file:///c:/anch/agent_core.py#L1432)）に必ず `"10_active_workspace"` が含まれるため、**JSONのみを返すべき Phase 1 司令（`LFM3 1.7B`）に対して `[WRITE_FILE: ` プリフィルと `DIRECT_WRITE_FORMAT_GUIDE` が強制注入**されます。
    2. 再生成呼び出しで `limit_think=0`（[3463行目](file:///c:/anch/agent_core.py#L3463)）が渡されるため、テンプレート仕様上プリフィル後に改めて `<think>` を開くモデルでは24トークン（[3220行目](file:///c:/anch/agent_core.py#L3220)）で即打ち切りになります。
    3. `/fastthink` から呼ばれる `_invoke_direct_burst_write`（[7865行目](file:///c:/anch/agent_core.py#L7865)）にも同じ `<think>...</think>` プリフィルが残っています。
  - **実行時に起きる症状**: Phase 1 / Phase 4 で思考が3000トークンに達すると JSON 出力が壊れて `cmd_parsed=None` になる、または Thinking モデルのチャットテンプレートと衝突して 400 エラー・空出力・誤った `[WRITE_FILE:` 誘導が発生します。
  - **推奨される修正方針**: assistant プリフィル（`<think>...</think>`・`[WRITE_FILE:`）を完全に撤去し、`_invoke_chat_once` に呼び出し用途（例: `response_mode="json" | "code" | "tool"`）を渡して、思考打ち切り時・反復中断時の再生成指示を「JSONのみ出力」／「````python ... ```` のみ出力」に正しく分離してください。（プリフィル完全撤去＆`response_mode` 分離済）

- [x] **[重要度: 高] [agent_core.py](file:///c:/anch/agent_core.py#L6323-L6379) `_crystallize_pipeline_step` & [agent_core.py](file:///c:/anch/agent_core.py#L1566-L1639) `get_ultrathink_metrics` & [agent_core.py](file:///c:/anch/agent_core.py#L6381-L6884) `_run_pipeline_turn`（修正済）** 【観点3・5】
  - **不具合・不整合の内容**: 新パイプライン `_run_pipeline_turn` において `/ultrathink` の Markdown クリーンコンテキスト管理要件が以下の4点で分断・未実装です：
    1. **`10_active_workspace/` 最大2ファイル制限 & `90_archive/` 自動整理が未稼働**: 毎ステップ `src_0001.py`, `src_0002.py`, ... が蓄積する一方で、`90_archive/` への退避処理（`_run_ultrathink_gc` 等）が一切呼ばれません。
    2. **`GLOBAL_INDEX.md` と `20_knowledge_base/INDEX_KB.md` が永遠に空テーブルのまま**: `_crystallize_pipeline_step` は `fact_XXXX.md` のみ生成して `hyp_XXXX.md` を作らず `INDEX_KB.md` も更新しません。一方 `get_ultrathink_metrics`（[1590行目](file:///c:/anch/agent_core.py#L1590), [1606行目](file:///c:/anch/agent_core.py#L1606)）は `HYP_` 行と `hyp_*.md` しか拾わないため、`_sync_global_index_from_files`（[6374行目](file:///c:/anch/agent_core.py#L6374)）が毎回 `UNVERIFIED=0 | VERIFIED=0 | REJECTED=0` の空テーブルで `GLOBAL_INDEX.md` を上書きします。直後の `_on_files_update()`（[6378行目](file:///c:/anch/agent_core.py#L6378)）が `GLOBAL_INDEX.md` を `plan_markdown` として UI に送るため、右パネルの計画表示も空で上書きされます。
    3. **隔離ワークスペース (`tool_isolated_ws/` → `trash_bin/`) が未使用**: `_run_pipeline_turn` では `enter_isolated_workspace` / `complete_isolated_workspace` / `_emit_trash_isolation_log` が一度も呼ばれないため、`/ultrathink`・`/normal`・`/longthink` の全パイプライン実行で一時ファイル隔離が働きません。
    4. **`plan.md` の保存先が3箇所に分散**: `/ultrathink` では `ultrathink/plan.md`・`sessions/<id>/plan.md`・`sessions/<id>/plan_master.md` に書かれますが、`tools.resolve_safe_path("plan.md")` は `ultrathink/10_active_workspace/plan.md` を指します。
  - **実行時に起きる症状**: `/ultrathink` を回しても `GLOBAL_INDEX.md` / `INDEX_KB.md` / `90_archive/` / UI の `UNVERIFIED・VERIFIED・REJECTED` カウンタが更新されず、`10_active_workspace/` にスクリプトが際限なく溜まり、一時ファイルも `trash_bin/` へ隔離されません。
  - **推奨される修正方針**: (a) `_crystallize_pipeline_step` で `10_active_workspace/` が2ファイルを超えた古いファイルを `90_archive/` へ自動退避し、`INDEX_KB.md` と `GLOBAL_INDEX.md`（`FACT_` もしくはステップ単位の `HYP_` 行）を自動同期する、(b) `get_ultrathink_metrics` がパイプライン生成の `fact_*.md` / ステップ進捗も正しく集計・表示できるよう整合させる、(c) Phase 2 の `write_file` / `run_python` 前後で `enter_isolated_workspace` / `complete_isolated_workspace` / `_emit_trash_isolation_log` を実行してください。（すべて実装・整合済）

- [x] **[重要度: 高] [agent_core.py](file:///c:/anch/agent_core.py#L6773-L6864) `_run_pipeline_turn`（修正済）** 【観点3・4】
  - **不具合・不整合の内容**: Phase 4 の停滞判定とユーザー相談停止ロジックに以下の3つの重大な不整合があります：
    1. **正当なリトライ成功時の `goal_streak` 誤爆**: Step 1 でエラーが出て Step 2 で同じ `step_goal` のまま修正・**成功**した場合でも、`goal_streak` が `2` になって Phase 4 が D1-2B ピボットを発動し、成功直後のアプローチを禁止してしまいます（[6773-6785行目](file:///c:/anch/agent_core.py#L6773-L6785)）。
    2. **独立検算（別手法で同じ正解数値を確認）の `stdout_streak` 誤爆**: Step 1 と Step 2 で別アルゴリズムの検算を実行し、正当に同一の計算結果（例: `42`）が出力されただけで `stdout_streak >= 2` となり、強制ピボット＆正解手法の禁止が起きます（[6767-6783行目](file:///c:/anch/agent_core.py#L6767-L6783)）。
    3. **規定回数到達時の `PAUSED_FOR_USER` 停止が未実装**: [6829行目](file:///c:/anch/agent_core.py#L6829) で `escalate_to_user` が常に `False` 固定であり、`pivot_count >= 5` 到達時（[6847-6864行目](file:///c:/anch/agent_core.py#L6847-L6864)）も `PAUSED_FOR_USER`（ユーザー相談停止・`status="paused"`）ではなく `harness_state="COMPLETED"` で強制完了してしまいます。さらに `pivot_count` は別サブタスクで正常進捗しても一切リセットされず、`/ultrathink` 終了時の `ultrathink_status` を `"IDLE"` に戻す通知も抜けています。
  - **実行時に起きる症状**: 正常に修復・検算できた直後に停滞扱いされて方針が破壊される一方、本当に解決不能な停滞に達しても `PAUSED_FOR_USER` で相談停止せず中途半端な `COMPLETED` 終了になります。
  - **推奨される修正方針**: (a) 当該ステップで `exit_ok and has_effective_output` が達成された場合は `goal_streak` をリセット（または `error_streak` のみに加え、同じコード/同じ目標での同一出力のみを `stdout_streak` 対象に限定）する、(b) 規定回数到達時（または D1-2B JSON の `escalate_to_user: true` 判定時）は `d1_supervisor` イベントに `escalate_to_user=True` と `user_consultation_message` を載せ、`_format_d1_escalation_report` + `harness_state="PAUSED_FOR_USER"` で安全停止する、(c) 異なるサブタスクが正常進行したら同一箇所カウンタ（`pivot_count`）をリセットしてください。（すべて実装・修正済）

- [x] **[重要度: 高] [agent_core.py](file:///c:/anch/agent_core.py#L8024-L8025) `_run_turn` & [agent_core.py](file:///c:/anch/agent_core.py#L6414-L6520) `_run_pipeline_turn`（修正済）** 【観点3・4】
  - **不具合・不整合の内容**:
    1. `_run_turn` が `/longthink` も含めてすべて `_run_pipeline_turn(..., is_ultrathink=False)` に流して即 `return` しているため、[8026-8945行目](file:///c:/anch/agent_core.py#L8026-L8945) の `/longthink` 動的サブエージェント編成および [6895-7731行目](file:///c:/anch/agent_core.py#L6895-L7731) の旧 `/ultrathink` ループ（計約1,750行）が到達不能なデッドコードになっています。また `_run_pipeline_turn` 内では `context_label` が `"NORMAL"` 固定（[6603行目](file:///c:/anch/agent_core.py#L6603), [6826行目](file:///c:/anch/agent_core.py#L6826)）で、`/longthink` 固有の `handoff_board.md` や `final_artifacts/` も一切更新されません。
    2. `_run_pipeline_turn` の Phase 1 プロンプト（[6500-6520行目](file:///c:/anch/agent_core.py#L6500-L6520)）は直前の `user_message` 1件しか参照せず、セッション内の過去会話（`session["messages"]`）を一切渡しません。さらに `/normal`・`/longthink` では毎ターン開始時（[6440-6442行目](file:///c:/anch/agent_core.py#L6440-L6442)）に `plan.md` / `plan_master.md` / `master_plan.md` を無条件で空テンプレートに上書き初期化します。
  - **実行時に起きる症状**: `/longthink` を選んでも `/normal` と同一の単線実行になり、`PAUSED_FOR_USER` 停止後や完了後にユーザーが追加指示を送っても「前の会話内容・前の計画」を失って最初からやり直しになります（`/ultrathink` では `NORTH_STAR.md` が1ターン目の内容のまま固定され、追加指示との整合も曖昧になります）。
  - **推奨される修正方針**: `/longthink` を新パイプラインに統合するなら `master_plan.md` / `final_artifacts/` / `context_label="LONGTHINK"` を正式設計し不要な約1,750行のデッドコードを整理してください。また、継続ターン・再開ターンでは直近の会話履歴要約を Phase 1 へ渡し、既存 `plan.md` を無条件消去しない（未完了タスクがある再開時は保持、または履歴へ退避する）設計にしてください。（デッドコード約1,757行削除・継続会話文脈/非破壊plan保持/`LONGTHINK`連携実装済）

---

### 重要度: 中（条件付き不具合・誤動作・UI/API契約ズレ）

- [x] **[重要度: 中] [agent_core.py](file:///c:/anch/agent_core.py#L6238-L6247) `_parse_json_object_from_thinking_response` & [agent_core.py](file:///c:/anch/agent_core.py#L6531-L6589) / [6664](file:///c:/anch/agent_core.py#L6664) / [6727](file:///c:/anch/agent_core.py#L6727) `_run_pipeline_turn`（修正済）** 【観点3】
  - **不具合・不整合の内容**:
    1. `_parse_json_object_from_thinking_response` はテキスト中で最初に見つかった任意の JSON 辞書を無条件返却するため、本文中の例示辞書（例: `{"x": 1}`）や、`visible_text` に JSON がない場合に `raw_content` フォールバック経由で `<think>...</think>` 内の思考途中ドラフト JSON（例: 仮の `{"status": "solved", ...}`）を誤採用する恐れがあります。
    2. Phase 1 が JSON を出さず通常文を返した場合、`cmd_vis[:400]` が `step_goal` に流用されて Phase 2 (`LFM3-Coder`) へ渡り、雑談やエラー文を Python 化しようとして空転します。逆に `/ultrathink` の Step 1 で検証実行ゼロ（`last_stdout_full == ""`）のままモデルが頭の中だけで `status="solved"` を返しても、そのまま検証なしで1ステップ終了します。
    3. Phase 2 のコード抽出（[6664行目](file:///c:/anch/agent_core.py#L6664)）が `c_vis or c_raw_content` を使うため、モデルが `<think>` 内で打ち切られて `c_vis == ""` のときに思考途中の未完成コードブロックを誤抽出・実行します。
    4. スクリプトがファイル出力等を行って `exit_code == 0` かつ `STDOUT` 空で成功した場合、`has_effective_output == False`（[6727行目](file:///c:/anch/agent_core.py#L6727)）となり Phase 3 の台帳更新も `active_pivot_strategy` のクリアも走らず、Phase 4 の `err_sig`/`out_sig` も空になるため進捗が記録されず無限ループ要因になります。
    5. Phase 1・2・4 が `_create_chat_completion_resilient` ではなく `_invoke_chat_once` を直接呼んでおり、LM Studio の一時的なタイムアウト・接続エラー時の自動リトライが効きません。
  - **実行時に起きる症状**: `<think>` 内 JSON/コードの誤抽出による早期終了や構文エラー、ファイル生成系スクリプト実行後の進捗無記録ループ、一時通信エラーでの即クラッシュが発生します。
  - **推奨される修正方針**: (a) JSON 抽出時は期待キー（司令なら `"status"` / `"step_goal"` / `"final_answer"`、D1 なら `"stuck_reason"` / `"pivot_strategy"`）を持つ**最後**の辞書を優先し、`<think>` 内部からの `status="solved"` 採用を禁止する、(b) Phase 2 は `c_vis` からのみ抽出する（`c_vis` 空なら抽出失敗として扱う）、(c) `exit_ok` でファイル新規作成/更新があれば `has_effective_output` 相当として Phase 3 へ進める、(d) `_call_thinking_json` と Phase 2 を `_create_chat_completion_resilient` 経由にしてください。（`required_keys` + `disallow_fallback_solved`・Step 1 未検証 `solved` ガード・`c_vis` 限定抽出・`extra_promoted` 進捗検知・`_create_chat_completion_resilient` 統合を修正済）

- [x] **[重要度: 中] [index.html](file:///c:/anch/static/index.html#L1678-L1708) `renderUltrathinkStatus` & [agent_core.py](file:///c:/anch/agent_core.py#L1630-L1639) `get_ultrathink_metrics` / [agent_core.py](file:///c:/anch/agent_core.py#L6375-L6376) / [6575-L6576](file:///c:/anch/agent_core.py#L6575-L6576)（修正済）** 【観点6】
  - **不具合・不整合の内容**:
    1. `get_ultrathink_metrics` の返却辞書には `gear`, `temperature`, `focus_files`, `last_commit` キーが存在しません（`undefined`）。一方、`index.html` の `renderUltrathinkStatus`（[1680行目](file:///c:/anch/static/index.html#L1680)）は `if (merged.gear === "IDLE" && ...)` の場合しか直前の実行中ギア状態を保持しないため、`files_update`（`tree.ultrathink` に `gear: undefined` を含む）が届くたびに条件が `false` になり、UI が `IDLE`・`Temp: 0.0`・`Focus: -`・`Git: -` にリセットされます。
    2. さらに `_crystallize_pipeline_step`（[6375-6376行目](file:///c:/anch/agent_core.py#L6375-L6376)）と `_run_pipeline_turn`（[6575-6576行目](file:///c:/anch/agent_core.py#L6575-L6576)）は `git_commit_snapshot(...)` の戻り値を捨てて `focus_paths=[]`, `last_commit=None` で `_publish_ultrathink_status` を呼んでいます。
  - **実行時に起きる症状**: `/ultrathink` 実行中にもかかわらず、ファイル書き込み・更新のたびに右パネルとチャット内ピルのギア表示が `⏸ IDLE` に戻り、`Focus` と `Git` コミット情報も常に `-` になります。
  - **推奨される修正方針**: `index.html` の保持条件を `(!merged.gear || merged.gear === "IDLE")` に修正して `last_commit` も引き継ぐとともに、バックエンドでは `git_commit_snapshot` の戻り値と `_select_active_focus_files(ut_dir)` の結果を `_publish_ultrathink_status` に渡してください。（`renderUltrathinkStatus` のギア/`last_commit` 保持およびバックエンドの `git_commit_snapshot` / `_select_active_focus_files` 連携を修正済）

- [x] **[重要度: 中] [tools.py](file:///c:/anch/tools.py#L129) / [L141-L148](file:///c:/anch/tools.py#L141-L148) / [L210-L220](file:///c:/anch/tools.py#L210-L220) `resolve_safe_path` & [L276](file:///c:/anch/tools.py#L276) `_is_temp_isolated_artifact` & [L318](file:///c:/anch/tools.py#L318) / [L387-L403](file:///c:/anch/tools.py#L387-L403) 隔離ワークスペース制御（修正済）** 【観点5】
  - **不具合・不整合の内容**:
    1. **二重ネストの抜け穴**: [217行目](file:///c:/anch/tools.py#L217)（`workspace/`）および [210行目](file:///c:/anch/tools.py#L210)（`shared_workspace/`）が `while` ではなく `if` 1回のみのため、`"workspace/workspace/foo.py"` や `"shared_workspace/shared_workspace/foo.py"`、あるいは `/longthink` の `"longthink/shared_workspace/foo.py"` でディレクトリ二重ネストが発生します。また `/ultrathink` の [141-148行目](file:///c:/anch/tools.py#L141-L148) も順序依存のため `"10_active_workspace/10_active_workspace/workspace/foo.py"` で `workspace/` が残ります。
    2. **正常ファイルの誤 `trash_bin/` 送りリスク**: `_is_temp_isolated_artifact`（[276行目](file:///c:/anch/tools.py#L276)）が `stem_lower.startswith(("tmp", ...))`（アンダースコアなし）で判定するため、`tmpl.html` やモデルが命名した `tmp_calc.py` のような正常生成物まで一時ファイル誤認で `trash_bin/` へ移動されます。
    3. **1MB 超ファイル欠落・不要な `20_knowledge_base/` 複製**: `enter_isolated_workspace`（[318行目](file:///c:/anch/tools.py#L318)）は 1MB 超の既存ファイルを隔離先へコピーしないため大規模データファイル参照が `FileNotFoundError` になります。また `complete_isolated_workspace`（[392-394行目](file:///c:/anch/tools.py#L392-L394)）は `/ultrathink` で `.py` 以外の全ファイル（`.csv`, `.json`, `.txt` 等）を `20_knowledge_base/` にも無差別コピーして知識ベースを汚染します。
    4. **`trash_bin` 末尾判定の漏れ**: [129行目](file:///c:/anch/tools.py#L129) の `"/trash_bin/" in f"/{cleaned_lower}"` は末尾スラッシュがない `"sub/trash_bin"` をすり抜けます。
  - **実行時に起きる症状**: モデルが冗長パスを出力した際に `workspace/workspace/` 等が作成されたり、隔離完了時に必要な出力ファイルが `trash_bin/` 送り・あるいは無関係な中間データで `20_knowledge_base/` が汚染されます。
  - **推奨される修正方針**: `resolve_safe_path` の接頭辞除去を固定点に達する `while` ループに統一し、`"/trash_bin/" in f"/{cleaned_lower}/"` に修正してください。`_is_temp_isolated_artifact` は `"tmp"` 単体ではなく `tmp_` や正規表現 `^tmp[0-9_]*$` に厳格化し、`20_knowledge_base/` への昇格は `fact_*.md` のみに限定してください。（すべて実装・修正済＋`enter_isolated_workspace` コピー上限を50MBへ緩和済）

- [x] **[重要度: 中] [agent_core.py](file:///c:/anch/agent_core.py#L774-L783) / [L1133-L1146](file:///c:/anch/agent_core.py#L1133-L1146) / [L2885-L2961](file:///c:/anch/agent_core.py#L2885-L2961) リロード処理 & [index.html](file:///c:/anch/static/index.html#L3563-L3565) / [L3721-L3727](file:///c:/anch/static/index.html#L3721-L3727)（修正済）** 【観点6】
  - **不具合・不整合の内容**:
    1. `reload_all_lm_studio_models` は Step 1〜2 で全モデルをエジェクト済みなのに、Step 3 の順次ロードで毎回 `select_lm_studio_model(..., keep_models=list(loaded_keep))` を呼んで再び不要モデルをアンロードします。ここで `_same_model`（[774-783行目](file:///c:/anch/agent_core.py#L774-L783)）が `@q8_0` 等の量子化サフィックスを区別してしまうため、[config.json](file:///c:/anch/config.json#L4) の `"lfm-3-coder-claude-distill@q8_0"` と LM Studio `/api/v1/models` の `key`（`"lfm-3-coder-claude-distill"`）が不一致になった場合、**3体目 (`LFM3 1.7B`) ロード時に直前にロードした 2体目 (`LFM3-Coder`) を自らアンロードしてしまう**リスクがあります。
    2. `load_plan` が空（一致モデル0件）のとき `reload_all_lm_studio_models` が `ok: True` を返し、1体もロードしていないのに成功トーストを表示します。
    3. `index.html` の `sendMessage()`（[3563-3565行目](file:///c:/anch/static/index.html#L3563-L3565)）がドロップダウン空値（自動検出）時に `null` ではなくハードコード既定値（`"d1-2B"`, `"lfm-3-coder-claude-distill"`, `"LFM3-1.7B"`）を送信するため、バックエンド側の `config.json` / 環境変数設定（[agent_core.py](file:///c:/anch/agent_core.py#L2548-L2550)）がバイパスされます。
    4. `start_chat_turn`（[2698行目](file:///c:/anch/agent_core.py#L2698)）で `"__NONE__"` が実モデル ID に上書きされたまま `self.state.model` に残るため、その後に引数省略で `reload_models` を呼ぶと `config.json` の `"main_model": "__NONE__"` が標準モデル名で上書きされます。
    5. `reloadAllModels()`（[3721-3724行目](file:///c:/anch/static/index.html#L3721-L3724)）で失敗時に `await refreshModels()` の後に `el("lmBadgeText").textContent = prevBadgeText` を実行しており、最新の接続状態（未接続等）が古い表示で上書きされます。
  - **実行時に起きる症状**: 「🔄 リロード」後にモデルが一部エジェクトされた状態になる、失敗時に接続バッジが古いまま残る、自動検出設定で `config.json` の指定モデルが無視される。
  - **推奨される修正方針**: `reload_all_lm_studio_models` 内の順次ロード時はアンロード工程をスキップ（`skip_unload=True`）するか `_same_model` で `@quant` サフィックスやプレフィックスを吸収し、`load_plan` 空時は `ok: False` を返してください。また `sendMessage()` は未選択時に `null` を送り、`reloadAllModels()` 失敗時の `prevBadgeText` 巻き戻しを削除してください。（すべて修正済＋`__NONE__` センチネル保持対応済）

- [x] **[重要度: 中] [agent_core.py](file:///c:/anch/agent_core.py#L3822-L3825) `_build_action_stagnation_signature` & [L4128](file:///c:/anch/agent_core.py#L4128) `_route_coding_model_via_d1`（レガシー/サブエージェント/`/fastthink` 経路）（修正済）** 【観点4】
  - **不具合・不整合の内容**:
    1. `_build_action_stagnation_signature` の正常結果署名が `res_head = res_clean.splitlines()[0][:110]` になっていますが、`tools.run_python` / `tools.run_command` の1行目は常に `"終了コード: 0"` です。そのため `_LoopStagnationTracker` を使用する経路（`_run_sub_agent` や旧 `/normal`・`/longthink`・`/ultrathink` ループ）では、**異なる Python スクリプトが2回連続で正常終了しただけで `res_sig = "res:ok:run_python:終了コード: 0"` が一致し、停滞誤爆**します。
    2. `/fastthink` から呼ばれる `_route_coding_model_via_d1`（[4128行目](file:///c:/anch/agent_core.py#L4128)）の `max_tokens=160`（および `_invoke_d1_supervisor` [4295行目](file:///c:/anch/agent_core.py#L4295) の `max_tokens=480`）は、Thinking モデルの `<think>...</think>` を途中で切断し JSON 抽出失敗を招きます。
    3. `/fastthink`（[7930行目](file:///c:/anch/agent_core.py#L7930)）でツール実行がエラーになった場合、`complete_isolated_workspace` が呼ばれず `tool_isolated_ws/task_fast_1/` が残留します。
  - **実行時に起きる症状**: `/fastthink` でルーターが `<think>` 途中切断でキーワードフォールバックに落ちる・エラー時に隔離フォルダが掃除されない。また旧ループやサブエージェントを再有効化した場合、正常な2連続 Python 実行で即 D1-2B 介入が誤爆します。
  - **推奨される修正方針**: `_route_coding_model_via_d1` の `max_tokens` を十分大きく（例: 2048〜4096）引き上げ、`_build_action_stagnation_signature` は `STDOUT` 本文を含めたハッシュ/抜粋で署名を生成するように修正してください。（`_route_coding_model_via_d1`・`_invoke_d1_supervisor` を `max_tokens=2048` へ引上げ、`STDOUT` SHA-1 署名化、`/fastthink` `try/finally` 隔離クリーンアップを修正済）

---

### 重要度: 低（UI 表示の軽微なズレ・エッジケース）

- [x] **[重要度: 低] [index.html](file:///c:/anch/static/index.html#L3260) / [L3294-L3303](file:///c:/anch/static/index.html#L3294-L3303) / [L3374](file:///c:/anch/static/index.html#L3374) `handleSSEEvent` & [main.py](file:///c:/anch/main.py#L207) `write_session_file`（修正済）** 【観点6】
  - **不具合・不整合の内容**:
    1. `index.html` [3294-3303行目](file:///c:/anch/static/index.html#L3294-L3303) の SSE 重複排除チェックに `work` の `label` / `arguments` / `result` が含まれていないため、同一ステップ内で同じツール名（例: `write_file` を2ファイル連続実行）の2件目が SSE 受信時に重複と誤認されて一時ドロップされます（500ms ポーリングで復帰）。
    2. `case "step":`（[3260行目](file:///c:/anch/static/index.html#L3260)）と `case "memory_update":` の `renderPlan`（[3374行目](file:///c:/anch/static/index.html#L3374)）に `isOtherSession` / `session_id` 一致チェックがなく、別セッション実行中に表示中セッションのステップ数や計画表示が上書きされます。
    3. `direct_burst`（[agent_core.py](file:///c:/anch/agent_core.py#L4767-L4779), [index.html](file:///c:/anch/static/index.html#L2171-L2197)）および `/fastthink` の最終応答生成（[agent_core.py](file:///c:/anch/agent_core.py#L7954-L7966)）では `raw_output` が記録・表示されません。
    4. [main.py](file:///c:/anch/main.py#L207) でセッションファイル編集時に `memory_update` を発火する対象一覧に `"plan_master.md"` が漏れています。
    5. [index.html](file:///c:/anch/static/index.html#L1449) のリロードボタン `title` に旧表記の `"選択中の4モデル構成"` が残っています。
  - **実行時に起きる症状**: 同一ステップ内での連続ツール表示の一時欠落、別セッション閲覧時のステップ/計画表示混線、Direct Burst 時の生出力確認不可。
  - **推奨される修正方針**: SSE 重複キーに `label` や `result` 長を追加し、`step` / `memory_update` にセッション判定を追加してください。（SSE重複判定・`step`/`memory_update` セッションガード・`direct_burst`/fastthink `raw_output`・`plan_master.md` SSE発火・リロードボタン文言すべて修正済）

- [x] **[重要度: 低] [agent_core.py](file:///c:/anch/agent_core.py#L940-L1047) `select_lm_studio_model` & [L1190-L1214](file:///c:/anch/agent_core.py#L1190-L1214) `MemoryManager.build_context_block` & [tools.py](file:///c:/anch/tools.py#L429-L430) `complete_isolated_workspace`（修正済）** 【観点5・6】
  - **不具合・不整合の内容**:
    1. `select_lm_studio_model` は FlashAttn/KV Q8_0 パラメータを落としたフォールバックペイロード（`{"model": target}` や JIT 呼び出し）で成功した場合でも、返却 JSON とメッセージに常に `FlashAttn=ON, KV=Q8_0` と記載します。
    2. `MemoryManager.build_context_block` が `ALLOWED_MEMORY_FILES`（`plan_master.md` を含む）を回すため、テンプレート未定義の空の `memory/plan_master.md` セクションがシステムプロンプトへ混入します。
    3. `tools.py` [429-430行目](file:///c:/anch/tools.py#L429-L430) でゴミ箱側ファイル名衝突時のリネーム先が `rel_rem.parent` を落としてフラット化します。
  - **実行時に起きる症状**: 実設定と異なるロード成功表示、不要な空プロンプトセクションの混入、ゴミ箱内での階層崩れ。
  - **推奨される修正方針**: 実際に成功したペイロードに応じて応答フラグ・メッセージを切り分け、`build_context_block` から `plan_master.md` の重複注入を除外し、ゴミ箱リネーム時は `dst_rem.parent` を維持してください。（すべて実装・修正済）

---

## 「問題なし」と確認された項目

- **`response_format` (`json_schema`) の残存チェック（観点2の一部）**: **問題なし**。`agent_core.py` を含む全ファイルから `response_format` / `json_schema` 指定は完全に除去されており、Thinking モデルでの `400 Unexpected empty grammar stack` は発生しません。
- **ID 採番メソッド名の一貫性（観点1の一部）**: **問題なし**。`_next_ultrathink_id` の定義（[agent_core.py](file:///c:/anch/agent_core.py#L5754)）と全6箇所の呼び出し名は完全に一致しており、`_next_ut_id` のような旧名残存はありません。
- **基本パストラバーサル防御（観点5の一部）**: **問題なし**。`WorkspaceTools.resolve_safe_path`、`SessionManager.resolve_session_file`、`main.py` の `/api/files/content` いずれも `.resolve()` 後の `parents` 検証を行っており、`../` やドライブ絶対パスによるサンドボックス脱出は防御されています。
- **主要 SSE イベント名と `raw_output` キーの契約（観点6の一部）**: **問題なし**。`thinking`, `d1_supervisor`, `d1_coder_route` の `raw_output`、`trash_isolation`、`ultrathink_status`、`/api/models/reload` の基本エンドポイント・リクエスト/レスポンスキー名はバックエンド（`main.py` / `agent_core.py`）とフロントエンド（`static/index.html`）間で一致しています（ただし上記の `ultrathink_status` ギア巻き戻し・`reload` 時の挙動は要修正）。
