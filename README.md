# クリスタルLM (CrystalLM)

Windows PC 上の **LM Studio**（Local Server `http://localhost:1234`）と連携して動作する、軽量モデル分業型のローカル自律 AI エージェントです。デスクトップアプリ（`pywebview` + Edge WebView2）と Web ブラウザの両方に対応しており、UI は `static/index.html` の単一ソースで常に同期されます。

## 主な機能

1. **デスクトップアプリ＆ブラウザ両対応（単一ソース同期）**
   - [start_app.bat](file:///c:/anch/start_app.bat) から、アドレスバーやタブのない専用ウィンドウ（Edge WebView2）として起動できます。ウィンドウを閉じるとバックグラウンドサーバーも自動停止します。
   - [start.bat](file:///c:/anch/start.bat) から通常の Web ブラウザ（`http://localhost:8000`）でも起動できます。
   - 配信レスポンスに `Cache-Control: no-store` 系ヘッダと更新時刻クエリ（`?v=<mtime>`）を付与し、モデル選択などの `localStorage` 設定を保持したまま常に最新の UI を読み込みます。

2. **タスクアプリ風ダークスレート 3 ペイン UI（外部 CDN 非依存）**
   - **左サイドバー**: 新規タスク作成、過去セッションの切り替え・削除、タスク状態バッジ（実行中スピナー / 確認待ちドット / 完了・待機）、モードタグ・更新時刻表示。
   - **上部ヘッダー**: 左右パネルの開閉、`Step / API` リアルタイムカウンター（`#stepBadge`）、LM Studio 接続状態、**`⚙ モデル` ポップオーバー**（4 スロット選択・`__NONE__` 兼用設定・一括エジェクト＆再ロード）。
   - **中央タイムライン＆フローティング入力バー**:
     - 新規タスク時のウェルカム画面（起動チップ付き）。
     - 実行中の細身プログレスラインと現在フェーズ表示。
     - ユーザー発言と最終回答の間にある中間プロセス（思考・ツール実行・D1 判定・ファクトチェック・隔離ログ）を 1 つにまとめる折りたたみグループ（手動の開閉状態を保持）。
     - 各ステップの `raw_output` 展開表示、コードブロックのワンクリックコピーボタン。
     - 停滞時の **`PAUSED_FOR_USER` 承認・再開カード**（「推奨方針で再開」「指示を追記して再開」ボタン付き）。
   - **右サイドパネル（開閉式・3 タブ）**:
     - `進捗`: UltraThink の進行状態・指標チップ・`D1_KNOWLEDGE.md` リンク・`GLOBAL_INDEX.md` / 計画表示。
     - `ファイル`: `workspace/` 内のファイルツリーと全画面 Workspace Viewer プレビュー。
     - `メモリ`: グローバル永続メモリ（`memory/*.md`）の閲覧・手動編集・保存。

3. **4 つの実行モード**
   入力欄下部のモード切替、またはプロンプト先頭のスラッシュコマンドで選択できます。
   - `/fastthink`: 高速な単一ステップ応答モード（D1 ゲートやツール循環を省略）。
   - `/normal`: 標準の自律実行モード（D1 の軽量介入・結果確認・検索精査・最終ファクトチェック付き）。
   - `/longthink`: 複数案比較（2〜4 候補の提案→D1 選択）と共有ワークスペース（`master_plan.md` / `handoff_board.md` / `final_artifacts/`）を使う長考モード。
   - `/ultrathink`: 最低 2 サイクルの検証（初回計算→独立検算）とクリーンコンテキスト台帳（`NORTH_STAR.md` / `GLOBAL_INDEX.md` / `10_active_workspace/` 最大 2 ファイル管理 / `20_knowledge_base/fact_*.md` / `90_archive/`）を自動維持する徹底検証モード。

4. **隔離ワークスペース＆多層永続メモリ**
   - 実行時の一時作業領域（`tool_isolated_ws/`）から正常な生成物を永続領域へ昇格し、純粋な一時ファイルのみを `trash_bin/` へ自動隔離します。
   - 全セッション共通の永続メモリ（`memory/` の `rule.md`, `profile.md`, `memory.md`, `plan.md`, `work_log.md`）と、セッション別の履歴・台帳・生成ファイル（`sessions/<id>/`）を分けて保存します。

## 簡単な仕組み（軽量 3 モデル分業 × D1-Core パイプライン）

単一の大型モデルに頼らず、3 つの軽量モデルを役割分担させてハーネス（Python）が制御します（`config.json` で設定可能。`メイン` と `コーダー` は `__NONE__` を指定することで `LFM3 1.7B` 等へ自動フォールバックします）。

| 役割 | 既定モデル例 | 担当処理 |
| --- | --- | --- |
| **司令・最終整形** | `LFM3 1.7B`（またはメイン） | 次ステップや複数案を JSON で提案し、最終的に D1 確認済み内容を自然な日本語 Markdown へ整形 |
| **純粋コード生成** | `LFM3-Coder` | Python コードブロックのみを生成（ハーネスが自動保存＆ `run_python` 実行） |
| **判断・監査・監督** | `d1-2b`（D1-Core） | 選択肢の採否、実行結果・Web 検索結果の精査、最終ファクトチェック（Veto 権）、停滞時のピボット指示・確認待ち停止 |

### 処理フロー（`/normal`・`/longthink`・`/ultrathink`）
1. **Phase 1（司令・案出し）**: 司令モデルが JSON で行動案を提示します（`/longthink`・`/ultrathink` では 2〜4 候補を理由・長所/短所・検証方法付きで提案）。
2. **Gate A（D1 介入・選択）**: `d1-2b` が最適案を選定・補正し、警戒リスクと必須チェック条件を付与します。
3. **Phase 2（実行）**: ハーネスが Python コードの自動保存・実行、ファイル読込、Web 検索を実行します。
4. **Gate B / Gate C（D1 結果確認・検索精査）**: `web_search` 直後に実在 URL を機械検証したうえで `d1-2b` が内容を精査します。コード実行後も `exit_code == 0` を含め毎回 `d1-2b` が単位・前提・桁感を審査します。
5. **Phase 3（台帳自動結晶化）**: `d1-2b` の確認を通過した根拠のみを `VERIFIED` として記録し、判断知見（`d1_judgment`）と確定根拠（`verified_evidence`）を `d1_ledger.jsonl` / `D1_KNOWLEDGE.md` に分離保存します。ユーザーから疑義や再確認が示された場合は `[DISPUTED]` として再検証を行います。
6. **Gate D（最終ファクトチェック＆日本語整形）**: 回答直前に `d1-2b` が最終判定（`pass` / `revise` / `uncertain`）を実施します。問題があれば差し戻し、上限到達時や Veto 時は棄却ドラフトを折りたたみに退避したうえで、D1 が確認した内容のみから日本語回答を生成します。

2 連続エラーや停滞が続いた場合は `d1-2b` が別方針へピボットし、規定回数到達時は `PAUSED_FOR_USER` で安全停止してユーザーの判断を仰ぎます。

## セットアップと起動方法

### 前提環境
- Windows 10 / 11
- Python 3.10 以上
- **LM Studio**（使用するモデルを配置し、Local Server `http://localhost:1234` を起動）

### 初回セットアップ
- [start.bat](file:///c:/anch/start.bat) を一度実行すると、仮想環境 `venv` が自動作成され、`requirements.txt`（`fastapi`, `uvicorn`, `openai`, `httpx`, `beautifulsoup4`, `ddgs`, `pydantic`, `pywebview` 等）がインストールされます。
- 手動で構築する場合:
  ```powershell
  python -m venv venv
  venv\Scripts\pip install -r requirements.txt
  ```

### 起動方法
- **デスクトップアプリとして起動（推奨）**: [start_app.bat](file:///c:/anch/start_app.bat) をダブルクリックします（コンソールウィンドウなしで専用アプリが起動します）。
- **ブラウザで起動**: [start.bat](file:///c:/anch/start.bat) をダブルクリックします（サーバー起動後、自動で `http://localhost:8000` が開きます）。

## 基本的な使い方

1. **LM Studio** の Local Server（`http://localhost:1234`）を起動した状態で、[start_app.bat](file:///c:/anch/start_app.bat) または [start.bat](file:///c:/anch/start.bat) を起動します。
2. ヘッダー右上の **`⚙ モデル`** を開き、各スロット（メイン / Supervisor / Coder / 1.7B）を確認・選択し、必要に応じて **一括リロード** を実行します。VRAM を節約したい場合は、メインやコーダーを `なし (__NONE__)` に設定できます。
3. 入力欄下部のモード切替（`Fast` / `Normal` / `Long` / `Ultra`）を選ぶか、先頭に `/fastthink`・`/normal`・`/longthink`・`/ultrathink` を付けて指示を送信します（`Enter` で送信、`Shift+Enter` で改行）。
4. 実行中はヘッダー直下の進捗ピルと `Step / API` カウンターで状況を確認できます。完了後は、回答の直前にある折りたたみプロセスを開いて思考・コード実行・D1 判定・ファクトチェック結果・`raw_output` を確認できます。
5. 右パネルの **`進捗` / `ファイル` / `メモリ`** タブから、生成ファイルや `D1_KNOWLEDGE.md`、`memory/*.md` を確認・編集できます。確認待ちカード（`PAUSED_FOR_USER`）が表示された場合は、「推奨方針で再開」または「指示を追記して再開」から続行します。

## 主なファイル・ディレクトリ構成

- `desktop_app.py`: `pywebview`（Edge WebView2）デスクトップアプリ本体
- `start_app.bat`: デスクトップアプリ起動ランチャー（`pythonw.exe`）
- `start.bat`: ブラウザ版起動ランチャー（初回 `venv` 自動構築付き）
- `main.py`: FastAPI バックエンドサーバー（SSE 配信・単一ソース HTML 配信）
- `agent_core.py`: 自律エージェント・4 モードパイプライン・D1-Core ゲート実装
- `tools.py`: ファイル操作・Python 実行・Web 検索・隔離ワークスペース管理
- `static/index.html`: デスクトップ／ブラウザ共通の 3 ペイン UI
- `config.json`: モデルスロット設定
- `requirements.txt`: Python 依存パッケージ一覧
- `memory/`: グローバル永続メモリ（`rule.md`, `profile.md`, `memory.md`, `plan.md`, `work_log.md`）
- `sessions/`: セッション別の会話履歴・`workspace/`・各種台帳・`D1_KNOWLEDGE.md`
