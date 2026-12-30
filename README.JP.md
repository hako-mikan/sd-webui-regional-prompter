# Regional Prompter
![top](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/top2.jpg)
- custom script for [AUTOMATIC1111's stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) 
- Different prompts can be specified for different regions

- [AUTOMATIC1111's stable-diffusion-webui](https://github.com/AUTOMATIC1111/stable-diffusion-webui) 用のスクリプトです
- 垂直/平行方向に分割された領域ごとに異なるプロンプトを指定できます

## Language control / 言語制御
ENGLISH: [![en](https://img.shields.io/badge/lang-en-red.svg)](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/main/README.md)

## 更新情報 2026.12.29.0000(JST)
- 新しい生成モード[V-Gate](#v-gate)を追加。全領域を1回の推論で描き分け、CFG 1でも動作します
- [NegPiP](#negpip)を内蔵。`(word:-1.0)`で、書いた領域からだけその要素を取り除けます。領域指定のないプロンプトでは画面全体に効きます
- Anima, Z-Image, MOSS-ImageでPromptモードに対応（V-Gateを使用）
- [Random](#random)分割を作り直し。大小の領域をテトリスのように敷き詰めた配置を自動で作り、人物が前後に重なる動きのある構図にします
- [Region Start](#regionstart)を追加(Forge Neo専用)。最初の数ステップだけ各領域を独立した1枚の画像として描き、人数の多い絵で誰かが消えたり混ざったりするのを減らします
- AnimaのAttentionモードで、self attentionのペナルティを[設定](#anima-penalty)で変更可能に。指定より多く人物が出るときに使います
- AnimaのAttentionモードで、領域を分けておくステップの割合(これまで35%固定)を[設定](#anima-end)で変更可能に
- Forge Neo 2.34に対応。領域ごとの長さが違うと`'list' object has no attribute 'shape'`が出ていました
- Forge NeoのSD1.5/SDXLで、Latentモードの領域が分かれず色が焼けたようになる問題を修正
- 領域に個別のLoRAがあると、共通プロンプトのLoRAが領域の数だけ重ねて適用され、複数のLoRAで絵が壊れる問題を修正(#422)
- A1111とreForgeで、複数の領域に書いた同じLoRAが重ねて適用される問題を修正
- 「disable convert 'AND' to 'BREAK'」使用時、Attentionモードで領域や共通プロンプトの中に`AND`があると絵が壊れる問題を修正(#426)
- Dynamic Promptsなどでバッチ内のプロンプトが異なるとき、領域が隣にずれる問題を修正(#403)
- A1111のAttentionモードで、ネガティブの長さが全領域の合計と同じとき、誤ったヘッド数で計算していた問題を修正
- 同じ条件のDDIM, PLMS, UniPCで、ポジティブとネガティブを取り違えていた問題を修正
- Forge NeoのAttentionモードで、Hires fixが`shape ... is invalid for input of size`で止まる問題を修正（Neoがサイズを丸めるため）
- Forge系のLatentとPromptモードの組み合わせで、CFGが倍増していた問題を修正
- 区切りのないネガティブが「Use common negative prompt」で消える問題、infotextの貼り付けでタブが切り替わらない問題を修正
- Regional Prompterを一度使うと、オフに戻した後も単体のNegPiPがプロンプトを`BREAK`や`AND`で区切って処理していた問題を修正
- sd-webui-vgate-regionalを同時に入れていると、Latentモードで領域が混ざる問題と、片方のパネルのチェックでもう片方が有効になる問題を修正
- プリセットの書き込み中にweb-uiが終了しても、プリセットが失われないように変更

**上記に当てはまる場合、以前のバージョンと絵が変わります。** 特に共通プロンプトにLoRAを書いていた場合は、書いたとおりの強度になります。効きが弱く感じたら強度を上げてください。

## 更新情報 2026.10.25.0100(JST)
- Forge NeoのMOSS-ImageにLatent/Attentionモードで対応
- 2026.09.04の更新以降、A1111とreForgeで`No module named 'backend'`のエラーが出て動作しなかった問題を修正
- LoRA Block Weightと併用すると、Regional Prompterのチェックボックスが LoRA Block Weight を切り替えてしまう(逆も)問題を修正。アコーディオンの要素IDが重複していました
- ForgeでLoRA stop stepが`object of type 'int' has no len()`で落ちる問題を修正(#400)
- ForgeのLatentモードでLoRAを2つ使うと、同じ設定でも生成のたびに効きが弱く/違う結果になる問題を修正(#400)
- Regional Prompterが有効かどうかに関わらず、生成のたびにForgeのon-the-fly LoRAをオフにしてしまい、GGUFや低bitのFluxでLoRAが使えなくなる問題を修正(#409)

## 更新情報 2026.09.04(JST)
- Forge NeoのZ-Image, Anima, Krea2に対応
- 上記モデルでCFGが領域数だけ倍になっていた問題を修正

| モデル \ モード | Latent | Attention | 領域別LoRA |
|---------------|--------|-----------|-------------|
| Z-Image       | ○      | △         | ×           |
| Krea2         | ○      | ○         | ×           |
| Anima         | ○      | ○         | ×           |
| MOSS-Image    | ○      | ○         | ×           |

○：対応  
△：風景や人物の描き分けは良好ですが、両方の領域がそれぞれ「無地の背景に置かれた単体の主役」を要求するような場合は一つに融合しがちです。  
×：非対応  

　領域別LoRAはU-Netのブロック名を前提としているため、これらのモデルでは対象が見つからず何も起こりません。

　これらのモデルはプロンプトを75トークンごとに分割しないため、SD/SDXLのように一つのプロンプトを切り分けることができません。代わりに領域ごとに個別にエンコードし、モデル自身のattentionの中で領域を分離します。画像トークンからは画像全体が見えたままなので一枚の絵としてまとまり、テキストは自分の領域のものだけが見えます。[こちら](https://note.com/gcem156/n/n5489ac014a55)で解説されている手法です。MOSS-Imageは系列の並びが逆で、画像の後にテキストが続きます。また2つのtext embedderブロックはテキストだけを見るので、ここでも領域ごとに分けています。トークンの格子が16pxなので、領域の境界が階段状になることがあります。

　Animaは単独のcross attentionを持つ構造なので、一つのsoftmaxの中で領域を分けることができません。こちらもcross attentionは同様にブロックし、加えてself attentionには閉じるのではなく小さなペナルティを与えます。適用するのはスケジュールの最初の1/3だけで、それ以降はマスクを外してモデルに領域をなじませます。これはComfyUI用の[Anima Regional Conditioning](https://github.com/Sen-sou/Comfyui-Anima-Regional-Conditioning)の手法に倣ったものです。self attentionを完全に閉じると分離は強くなりますが、各領域が自分の半分だけで構図を組むためコラージュになります。ペナルティの値は[設定](#anima-penalty)で変更できます。

　これらのモデルでのAttentionモードは、2領域ならLatentモードとほぼ同等の速度で、領域を増やすほど有利になります（モデルの実行は領域数に関わらず1回です）。ただし通常の生成よりは低速です。SageAttentionなどの融合カーネルはマスク引数を受け取っても無視するため、マスクを使う計算はPyTorch標準のattentionを通す必要があります。

## 更新情報 2025.01.27.0100(JST)
- いくつかのバグフィックス(Forge関連)
- ForgeにおいてLatentモード対応、領域別LoRA対応（基本的なLoRAしか試してません。）

| クライアント| A1111 | Forge| reForge       |
|------------------|--------------------|---------------|---------------|
| Attention Mode   | ○                 | ○            | ○            |
| Latent Mode      | ○                 | △             | △             |
| LoRA (Latent)           | ○                 | ○             | ×             |

○：対応  
△：一部対応：バッチサイズを大きくすると正常に動作しない。正常に動作しないバッチサイズはVRAM環境による。  
×：非対応  

## 更新情報
- 新機能「[差分生成・差分アニメ](differential_ja.md)」
- [APIを通しての利用について](#apiを通した利用方法)
- プロンプトによる領域指定の[チュートリアル](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/main/prompt_ja.md)
- 新機能 : [インペイントによる領域指定](#inpaint) (thanks [Symbiomatrix](https://github.com/Symbiomatrix))
- 新機能 : [プロンプトによる領域指定](#divprompt) 


[Symbiomatrix](https://github.com/Symbiomatrix)氏の協力によりより[柔軟な領域指定](#2次元領域指定実験的機能)が可能になりました。


# 概要
Latent couple extentionではプロンプトごとにU-Netの計算を行っていますが、このエクステンションではU-Netの内部でプロンプトごとの計算を行います。詳しくは[こちら](https://note.com/gcem156/n/nb3d516e376d7)をご参照ください。アイデアを発案されたfurusu様に感謝いたします。

## 使い方
次の画像の作り方を解説しつつ、使い方を説明します。  
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/sample.jpg)  
以下がプロンプトです。
```
green hair twintail BREAK
red blouse BREAK
blue skirt
```
設定
```
Active : On
Use base prompt : Off
Divide mode : Vertical
Divide Ratio : 1,1,1
Base Ratio : 
```
この設定では縦方向に三分割し、上から順にgreen hair twintail ,red blouse ,blue skirtというプロンプトを適用しています。
### Active  
ここにチェックが入っている場合有効化します。

### Prompt
領域別のプロンプト同士はBREAKで区切ります。水平の場合は左から、垂直の場合は上から順にプロンプトを入力します。
ネガティブプロンプトもBREAKで区切ることで領域ごとに設定できますが、BREAKを入力しない場合すべての領域に同一のネガティブプロンプトが設定されます。

### Use base prompt
ベースプロンプトとはすべての領域に共通のプロンプトを使用したい場合チェックを入れます。領域で一貫した場面にしたい場合などは使ってください。
ベースプロンプトを使用する場合、BREAK区切られた最初のプロンプトがベースとして扱われます。
ADDBASEが入力された場合、自動的にオンになります。

### Base ratio
ベースプロンプトの比率を設定します。0.2と入力された場合、ベースの割合が0.2になります。領域ごとにも指定可能で、0.2,0.3,0.5などと入力できます。単一の値を入力した場合はすべての領域に同じ値が適応されます。

### Divide ratio
領域の広さを指定します。1,1,1と入力した場合、三分割されます(33,3%,33,3%,33,3%)。3,1,1と入力した場合60%,20%,20%となります。小数点でも入力可能です。0.1,0.1,0.1は1,1,1と同じ結果になります。

### calcutation mode  
内部ではAttention modeではBREAKを使用し、Latent modeではANDを使用しています。AND/BREAKは使用するmodeに応じて自動的に変換されますが、BREAK,ANDどちらをプロンプトに入力していても問題ありません。
#### Attention  
通常はこちらを使用して下さい
#### Latent
LoRAを分離したい場合こちらを使用して下さい。生成時間は長くなりますが、ある程度LoRAを分離できます。

[ねんどろいど](https://civitai.com/models/7269/nendoroid-figures-lora),
[figma](https://civitai.com/models/7984/figma-anime-figures)LoRAを左右に分離して作成した例。  
<img src="https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/sample2.jpg" width="400">

#### <a id="v-gate">V-Gate</a>
AttentionモードとLatentモードは領域ごとに計算して結果を合成します。V-Gateは全領域を含む1つのプロンプトでモデルを1回だけ動かし、attentionのValueだけを変えます。各領域では自分のプロンプトの単語を強め、他の領域の単語を差し引きます。1枚の絵としての構図が保たれ、境界が目立ちにくく、CFG 1でも動作します。

| | SD1.5, SDXL | Anima | Z-Image, Lumina2 | MOSS-Image | Krea2, Flux |
|---|---|---|---|---|---|
| A1111, reForge, Forge | ○ | - | - | - | × |
| Forge Neo | ○ | ○ | ○ | ○ | × |

対応していないモデルではAttentionモードで生成します。

- Own strength：領域自身の単語を強める度合い。1で変化なし
- Cross strength：他の領域の単語を残す度合い。1で変化なし、0で除去、マイナスで遠ざけます
- Border of the regions：`exact_mask`はマスクに従い、`voronoi_soft`は領域同士をなじませます。細い領域が多いとき、`voronoi_soft`では隣の色が混ざりやすくなります
- Apply (word:1.5) to the Values as well：構図をずらさない強調です。Own strengthに掛け合わされるので、(word:1.1)はそのままの語より少し強くなります。強調に対応していないモデルでも効きます

Matrix, Mask, Prompt(Prompt-Ex)は他のモードと同じように使えます。LoRAの領域別適用と、ネガティブプロンプトの領域指定はできません。V-Gateはsd-webui-vgate-regionalから取り込んだものです。同拡張にあるMiniMax-H3用のコードは、動作するweb-uiがまだないため含めていません。

Promptでは分割比(Divide Ratio)を使わず、絵の中で各プロンプトの位置を探します。並び順は指定できないので、人物を順に並べるときはMatrixを使ってください。Own strengthとCross strengthは、Promptでは同じ値でも強めに効きます。

### <a id="negpip">NegPiP</a>
「NegPiP」にチェックを入れると、マイナスの重みを付けた単語が描かれにくくなります。3つのモードすべてで、書いた領域にだけ効きます。
```
2girls, street ADDCOMM silver hair, (glasses:-1.5) ADDCOL orange hair, round glasses
```
共通プロンプトやベースプロンプトに書くと全領域に効きます。共通プロンプトと領域の両方に同じ単語がある場合、重ねずに1回だけ、領域側の重みで効きます。Regional Prompterが有効なら、領域指定のないプロンプトでも使えます。重みは-0.5から-2程度が目安です。Krea2では効きが弱めです。Animaでは、AttentionとLatentの強さをV-Gateに近づけてあります。領域指定のないプロンプトでは、単体の拡張と同じくその5倍で効きます。

[sd-webui-negpip](https://github.com/hako-mikan/sd-webui-negpip)と同じ手法です。両方入れても構いません。Regional Prompterが有効で「NegPiP」にチェックがある間は、単体のNegPiPはチェックの状態に関わらずその生成では無効になります。それ以外の場合と、ADetailerによる顔の描き直しでは、単体のNegPiPがこれまでどおり動作します。

### Split mode
分割方向を指定します。水平、垂直方向が指定できます。

### Use common prompt
このオプションを有効化すると最初のプロンプトをすべてのプロンプトに加算します。
`ADDCOMM`が入力された場合自動的にオンになります。
```
best quality, 20yo lady in garden BREAK
green hair twintail BREAK
red blouse BREAK
blue skirt
```
このようなプロンプトがあるときに、この機能を有効化すると以下のように扱われます。
```
best quality, 20yo lady in garden, green hair twintail BREAK
best quality, 20yo lady in garden, red blouse BREAK
best quality, 20yo lady in garden, blue skirt
```
よって、3つの領域に分ける場合4つのプロンプトをセットする必要があります。Use base promptが有効になっている場合は5つ必要になります。設定順はcommon,base, prompt1,prompt2,...となります。

### 2次元領域指定(実験的機能)
領域を2次元的に指定できます。特別なセパレイター(`ADDCOL/ADDROW`)を用いることで領域を縦横に分割することができます。左上を始点として、`ADDCOL`で区切ると横方向、`ADDROW`で区切ると縦方向に分割されます。分割の比率はセミコロンで区切られた比率で指定します。以下に例を示します。`BREAK`のみで記述し、比率のみで記述することも可能ですが、明示的にCOL/ROWを指定した方がわかりやすいです。最初のセパレーターとして`ADDBASE`を使用すると、ベースプロンプトになります。比率を指定しない場合や比率がセパレーターの数と一致しないときは自動的にすべて等倍として処理されます。`ADDCOMM`を最初のセパレーターとして入力した場合共通プロンプトになります。Divide modeで選択された方向は有効であり、上から/左から順に`ADDCOL/ADDROW`が処理されます。

```
(blue sky:1.2) ADDCOL
green hair twintail ADDCOL
(aquarium:1.3) ADDROW
(messy desk:1.2) ADDCOL
orange dress and sofa
```

```
Active : On
Use base prompt : Off
Divide mode : Columns
Divide Ratio : 1,2,1,1;2,4,6
Base Ratio : 
```

![2d](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/2d.jpg)

### <a id="random">Random</a>
`Main Splitting`で`Random`を選ぶと、大小の領域をテトリスのように隙間なく敷き詰めた配置を自動で作ります。縦や横に等分すると全員が同じ大きさで横一列に並びますが、Randomでは大きさと位置がばらけるので、人物が前後に重なる構図になります。Attention, Latent, V-Gateのすべてで使えます。複数の人物を描き分けるならV-Gateがおすすめです。
```
6girls, fighting, dynamic pose BREAK
1girl, red hair, red dress BREAK
1girl, orange hair, holding hammer BREAK
...
```
領域の数はプロンプトの区切りの数で決まります。`ADDCOL`, `ADDROW`, `BREAK`のどれで区切っても同じです。

- Divide Ratio：各領域の平均的な大きさです。`2,1,1`なら1番目の領域が他の2倍ほどになります。足りない分は1として扱います
- layout seed：配置を決めるシードです。-1では画像のシードに合わせて毎回変わります。使った値は画像の生成情報に記録され、読み込むと同じ配置に戻ります
- difference in size：領域の大きさの差です。0でほぼ同じ、1で最も差が付きます
- shuffle and keep：新しい配置を作って表示し、そのシードに固定します
- new one for each seed：layout seedを-1に戻します
- visualize and make template：画像のサイズとプロンプトに合わせた配置を表示します。layout seedが-1のときは一例です

layout seedが-1のとき、配置は1回のバッチの中でも画像ごとに変わります。気に入った画像は、そのシードだけで同じ配置を再現できます。バッチの全員を同じ配置にするには、layout seedに数値を入れてください。

## <a id="regionstart">Region Start</a>
Forge Neo専用。最初の数ステップだけ、各領域を切り出して独立した1枚の画像として描きます。残りのステップは、選んだCalc Mode(Attention, Latent, V-Gate)で全体を1枚の絵として仕上げます。

モデルは`6girls`を絵全体の話として読むため、6分の1の領域を割り当てられた人物は消えたり、隣と混ざったりしがちです。Region Startでは構図が決まる間、それぞれの領域を「1人だけの小さな画像」として描くので、全員が出やすくなります。[Random](#random)との組み合わせで特に効果があります。

スライダーで、全ステップのうちどれだけをこの方法で描くかを指定します。0でオフです。目安は次のとおりです。

|モデル|目安|
|----|----|
|Anima, Krea 2, MOSS-Image|0.35|
|SDXL|0.3|
|Z-Image|0.25|
|SD1.5|0.2|

- 領域の境目がコマ割りのように残るときは値を下げ、人が足りないときは値を上げてください
- 人数の指定は自動で読み替えます。共通プロンプトの`6girls`は、領域が6つなら各領域で`1girl`になります。人数が領域の数より少ないときは風景の領域があるとみなし、人数の指定を外します。領域のプロンプトに`1girl`や`2girls`と書いてあれば、そちらに従います
- 空の領域と、マスクで塗られていない部分は、いつもどおり全体の絵として描きます
- txt2imgの最初の生成だけで働きます。img2img, Hires. fixの2回目, Promptモードでは働きません
- この間、NegPiPとControlNetは各領域に効きません。それ以降のステップでは通常どおり効きます
- 値は画像の生成情報に記録されます

## <a id="inpaint">Mask regions aka inpaint+ (experimental function)</a>
 手描きマスク、またはアップロードされたマスクを使って領域を指定することができるようになりました。
- まず、`Columns` / `Rows` の横にある `mask divide mode` に切り替えていることを確認してください。そうしないと、マスクは無視され、領域は通常通り分割されます。
- キャンバスの幅と高さを希望する画像に合わせて設定し、`create mask area`を押してください。異なる比率やサイズを指定すると、マスクが正確に適用されないことがあります。（インペイントの「リサイズだけ」のように）。
- キャンバス領域に必要な領域の輪郭を描くか、完全に塗りつぶした後、`draw region`を押してください。これにより、マスクに対応する塗りつぶし多角形が追加され、`region` の番号に従って色が付けられます。
- draw region` を押すと、region が +1 ずつ増えていき、次のregion を素早く描画することができます。また、後でマスクを作るためにどのリージョンが使われたかのリストも保持されます。現在、最大で ~360~ 256 のリージョンが使用できます。
- 既存のリージョンに追加するには、以前に使用された色を選択し、通常通り描画することが可能です。現在のところ、新しいマスク領域以外の領域をクリアする方法はありません（そのうちクリア機能は追加されるかもしれません）。
- `make mask`ボタンは、以前に描いたリージョンについて、`region`の番号で指定されたマスクを表示します。マスクはリージョン固有の色によって検出されます。
- リージョンマスクの準備ができたら、いつも通りプロンプトを書きます： 分割比率は無視されます。`base ratio`は各リージョンに適用されます。すべてのオプションがサポートされ、すべての BREAK / ADDX キーワード (ROW/COL は BREAK に変換されるだけです)。アテンションモードとレイテンモードがサポートされています。
- ベースはマスクモードでは特別な変化をします： base が off のとき、色がついていない領域は最初のマスクに追加されます (したがって、最初のプロンプトで埋められるべきです)。base がオンのとき、色のついていないリージョンは base のプロンプトを反映します、色のついたリージョンは通常の base のウェイトを受け取ります。このため、baseはbase weight = 0で、シーン/背景を指定するのに特に便利なツールです。
- 描画の代わりにマスクをアップロードしたい人向けです： この機能はまだ **非常に多くのWIP** であることに注意してください。マスクを適用するためには、すべての色に何らかのタグを付ける必要があります（コードでLCOLOUR変数を変更するか、手動で各色を画像に追加してください）。色はすべて `HSV(degree,50%,50%)` の変形で、 degree (0:360) は以前のすべての色から最大に離れた値として計算されます（そのため、色は容易に区別できます）。最初のいくつかの値は、基本的に 0、180、90、270、45、135、225、315、22.5などです。色の選択によって、どの領域に対応するかが決まります。

![RegionalMaskGuideB](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/RegionalMaskGuideB.jpg)

### visualise and make template
複雑な領域指定をする場合など領域を可視化して、テンプレートを作成します。

![tutorial](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/tutorial.jpg)

入力を終えてボタンを押すと、画像のように領域とテンプレートが出力されます。テンプレートをコピペして使用して下さい。以下は入力例と出力結果です。

```
fantasy ADDCOMM
sky ADDROW
castle ADDROW
street stalls ADDCOL
2girls eating and walking on street ADDCOL
street stalls
```

![tutorial](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/sample3.jpg
)


'1,1;2,3,2;3,2,3'を指定してColumnsを選んだ場合、  
![flip](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/msapmle1.png)  
Rowsに変えると  
![flip](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/msapmle2.png)  
flipを有効にすると
![flip](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/msapmle3.png)	

## <a id="divprompt">region specification by prompt (experimental)</a>
プロンプトによる領域指定です。これまでの領域指定では分割された領域に対してプロンプトを設定していました。この領域指定にはいくつかの問題があり、例えば縦に分割した場合、指定したオブジェクトがそこに限定されてしまします。プロンプトによる領域指定では指定したプロンプトを反映した領域が画像生成中に作成され、そこに対応したプロンプトが適用されます。よって、より柔軟な領域指定が可能になります。以下に例を示します。`apple printed`は`shirt`にだけ効果が反映されて欲しいわけですが、shirtには反映されず、林檎の現物が出てきたりするわけです。
```
lady smiling and sitting, twintails green hair, white skirt, apple printed shirt
```
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample1.png)
そこで`apple printedの強度を1.4にするとこうなるわけです。

![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample4.png)
プロンプトによる領域指定ではshirtに対して領域を計算して、そこに`apple printed`を適用します。
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample6.png)
```
lady smiling and sitting, twintails green hair, white skirt, shirt BREAK
(apple printed:1.4),shirt
```
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample2.png)
すると、目的の効果が得られるわけです。これまでの領域指定ではshirtの位置を詳細に指定しなければいけなかったわけですが、その必要がなくなりました。
### つかいかた
### 書式
```
baseprompt target1 target2 BREAK
effect1, target1 BREAK
effect2 ,target2
```
まず、ベースプロンプトを書きます。ベースプロンプトにはマスクを作成する単語（target1、target2）を書きます。次にBREAKで区切ります。次に、target1に対応するプロンプトを書きます。そしてカンマを入力しtarget1を記載します。ベースプロンプトのtargetの順番とBREAKで区切られたtargetの順番は前後しても問題ありません。targetは大まかな単語でも問題なく、例えば`tops`と指定して、`effect`に`red camisole`などと書いてもいいわけです。

```
target2 baseprompt target1  BREAK
effect1, target1 BREAK
effect2 ,target2
```
ベースプロンプトの順番は考慮されません。effectの順番は考慮されます。

### threshold
プロンプトによって作られるマスクの判定に使われる閾値です。これは対象となるプロンプトによって範囲が大きく異なるのでマスクの数だけ設定できます。複数の領域を使うときはカンマで区切って入力して下さい。例えば髪は領域が曖昧になりがちなので小さな値が必要ですが、顔は領域が大きくなりがちなので小さな値が必要です。これはBREAKで区切られた順に並べて下さい。

```
a lady ,hair, face  BREAK
red, hair BREAK
tanned ,face
```
`threshold : 0.4,0.6`
単一の値が入力された場合、すべての領域に同じ値が適用されます。

### Prompt and Prompt-EX
領域がかぶった場合の計算方式です。Promptだと加算されます。Prompt-EXだと順番に上書きされます。つまり、target1とtarget2の領域が重複していた場合、target2の領域が優先されます。target1にtopsを指定してthretholdを小さくして大きな領域にして、target2をbottomsとしてthresholdを大きくすれば良い分離が得られます。この場合、targetは領域が大きい順に記載されるべきです。

### Accuracy
12 x 512 サイズの場合、Attention modeではU-netの深い領域では 8 x 8 で計算されます。これでは小さい領域しては意味をなしません。よって領域の浸食が起きやすくなります。Latentモードでは 64*64で計算されるため領域が厳密になります。
```
girl hair twintail frills,ribbons, dress, face BREAK
girl, ,face
```
Prompt-EX/Attention
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample5.png)
Prompt-EX/Latent
![prompt](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/psample3.png)



### ベースと共通の違い
```
a girl ADDROMM(or ADDBASE)
red hair BREAK
green dress
```
と言うプロンプトがあった場合、共通の場合には領域1は`a girl red hair`というプロンプトで生成されます。ベースの場合で比率が0.2の場合には` (a girl) * 0.2 + (red hair) * 0.8`というプロンプトで生成されます。基本的には共通プロンプトで問題ありません。共通プロンプトの効きが強いという場合などはベースにしてみてもいいかもしれません。

## 設定
###Hide subprompt masks in prompt mode
プロンプトモードにおいて、生成されたマスクを表示しない

###Disable ImageEditor
マスクエディターを無効化する(一部のbrowserにおいてCPU使用率が100％になる問題に対処)

###Use old active check box
古いActiveボタンを使用する(TabExtentionを使用するとき)

### <a id="anima-penalty">Anima, Attention mode: penalty on the self attention between regions</a>
Forge Neo専用。構図が決まるまでの間、領域同士をどれだけ強く分けるかを-2から0で指定します。初期値は-0.6です。値は画像の生成情報に記録されます。
- 初期値では、隣にすでに人がいることが領域に伝わりにくく、指定より多く人物が出ることがあります。人物を並べるときは0にしてください(4人までなら-0.1でもほぼ合います)。6人以上では0でも1人ほど多く出ることがあり、V-Gateの方が確実です
- 0に近づけるほど、夜と昼のように雰囲気や背景の違う領域が混ざりやすくなります

### <a id="anima-end">Anima, Attention mode: share of the steps in which the regions are held apart</a>
Forge Neo専用。全ステップのうち、最初のどれだけの間領域を分けておくかを0から1で指定します。初期値は0.35です。値は画像の生成情報に記録されます。
- それ以降は領域の制限がなくなり、全体が1枚の絵としてなじみます。その分、髪や服の特徴が隣と混ざりやすくなります
- 1に近づけるほど特徴は混ざりにくくなり、構図は領域の境界に縛られます

## APIを通した利用方法
APIを通してこの拡張を利用する場合には次の書式を使います。
```
  "prompt": "green hair twintail BREAK red blouse BREAK blue skirt",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args": [True,False,"Matrix","Vertical","Mask","Prompt","1,1,1","",False,False,False,"Attention",False,"0","0","0",""]
}}
```
`args`の各設定は下の表を参照して下さい。No.は順番に対応します。typeがtextになっている場合は`""`で囲って下さい。3-6のモード設定は3.のモードで選択したモードに対応するサブモード以外は無視されます。17.のマスクは画像データのアドレスを指定して下さい。アドレスは絶対パスか、web-uiルートからの相対パスが利用できます。マスクはマスクの項で指定された色を使用して作成して下さい。

|  No.  |  setting  |choice| type  | default |
| ---- | ---- |---- |----| ----|
|  1  |  Active  |True, False|Bool|False| 
|  2  | debug   |True, False|Bool|False| 
|  3  | Mode  |Matrix, Mask, Prompt|Text| Matrix|
|  4  | Mode (Matrix)|Horizontal, Vertical, Columns, Rows, Random|Text|Columns
|  5  | Mode (Mask)| Mask |Text|Mask 
|  6  | Mode (Prompt)| Prompt, Prompt-Ex |Text|Prompt
|  7 |  Ratios||Text|1,1,1
|  8 |  Base Ratios  |  |Text| 0
|  9 |  Use Base  |True, False|Bool|False| 
|  10 | Use Common |True, False|Bool|False| 
|  11 | Use Neg-Common   |True, False|Bool| False| 
|  12 | Calcmode| Attention, Latent, V-Gate | Text  | Attention
|  13 | Not Change AND   |True, False|Bool|False| 
|  14 | LoRA Textencoder  ||Text|0|  
|  15 | LoRA U-Net   |  | Text  | 0
|  16 | Threshold   |  |Text| 0
|  17 | Mask   |  | Text | 
|  18 | LoRA stop step   |  | Text | 0
|  19 | LoRA Hires stop step   |  | Text | 0
|  20 | flip   |True, False| Bool | False
|  21 | NegPiP   |True, False| Bool | True
|  22 | V-Gate: (word:1.5)をValueにも適用   |True, False| Bool | True
|  23 | V-Gate: Own strength   | 0.8 - 3.0 | Number | 1.6
|  24 | V-Gate: Cross strength   | -3.5 - 1.0 | Number | -1.2
|  25 | V-Gate: 境界   | exact_mask, voronoi_soft | Text | exact_mask
|  26 | Random: layout seed   | -1, 0 - 4294967295 | Number | -1
|  27 | Random: 大きさの差   | 0 - 1 | Number | 0.5
|  28 | Region Start (Forge Neo)   | 0 - 1 | Number | 0

21以降は省略できます。

### 設定例
#### Matrix
```
  "prompt": "green hair twintail BREAK red blouse BREAK blue skirt",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args": [True,False,"Matrix","Vertical","Mask","Prompt","1,1,1","",False,False,False,"Attention",False,"0","0","0",""]
}}
```
結果
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/asample1.png)  

#### Mask
```
   "prompt": "masterpiece,best quality 8k photo of BREAK (red:1.2) forest BREAK yellow chair BREAK blue dress girl",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args":	[True,False,"Mask","Vertical","Mask","Prompt","1,1,1","",False,True,False,"Attention",False,"0","0","0","mask.png"]
```
使用したマスク
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/mask.png)  
結果
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/asample2.png)  

### Prompt
```
 "prompt": "masterpiece,best quality 8k photo of BREAK a girl hair blouse skirt with bag BREAK (red:1.8) ,hair BREAK (green:1.5),blouse BREAK,(blue:1.7), skirt BREAK (yellow:1.7), bag",
	"alwayson_scripts": {
		"Regional Prompter": {
			"args":	[True,False,"Prompt","Vertical","Mask","Prompt-EX","1,1,1","",False,True,False,"Attention",False,"0","0","0.5,0.6,0.5",""]
}}
```
![sample](https://github.com/hako-mikan/sd-webui-regional-prompter/blob/imgs/asample3.png)  

## トラブルシューティイング
### Input type (struct c10::Half) and bias type (float) should be the same
　MIDVRAMオプションなどを使用している時にLoRAなどを使用している場合に上記エラーが出るときには"Use LoHa or other"オプションを有効にして下さい。

### IndexError: list index out of range
#### context = contexts[:,tll[i][0] * TOKENSCON:tll[i][1] * TOKENSCON,:]
#### fil = self.filters[a + b*areas]
BREAKなどの数と領域の数が一致しないときに発生します。use base などにチェックが入っている場合には外して試してみてください。

### 謝辞
Attention coupleを提案された[furusu](https://note.com/gcem156)氏、Latent coupleを提案された[opparco](https://github.com/opparco)氏、2D生成のコード作成に協力して頂いた[Symbiomatrix](https://github.com/Symbiomatrix)に感謝します。



