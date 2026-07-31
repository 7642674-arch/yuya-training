# 勇也式 肉体改造カレンダー(PWA版)

ホーム画面から全画面起動できる完全アプリ版。Claudeログイン不要・オフライン動作OK。
データ(チェック・体重・バレー曜日)はスマホ本体のlocalStorageに保存されます。

## 公開手順(GitHub Pages・5分)

1. GitHubで新しいリポジトリを作る(例: `yuya-training` / Public)
2. この5ファイルをすべてアップロード
   - index.html / manifest.webmanifest / sw.js / icon-192.png / icon-512.png
3. リポジトリの Settings → Pages → Branch を `main` にして Save
4. 1〜2分後に `https://<ユーザー名>.github.io/yuya-training/` で公開される

※Claude Codeを使うなら、このフォルダで
「このフォルダをGitHubの新規リポジトリにpushしてGitHub Pagesで公開して」
と頼むだけでOK。

## スマホでアプリ化

- iPhone: 公開URLをSafariで開く → 共有ボタン → 「ホーム画面に追加」
- Android: Chromeで開く → メニュー → 「アプリをインストール」

以降はホームのアイコンから全画面でネイティブアプリのように起動します。

## 注意

- データはその端末のブラウザに保存。Safariの履歴・サイトデータを全消去すると消えるので注意
- リポジトリをPublicにしたくない場合はPrivate+Cloudflare Pages等でも可
- アプリを更新した時は index.html を差し替えて、sw.js の `yuya-v1` を `yuya-v2` に上げるとキャッシュが更新される
