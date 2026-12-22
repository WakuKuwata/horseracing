# 未返却ジョブのactive有無だけの補足

14:34:37 JSTの固定scope metadataは200返却/872総数でoverflow。返却分の状態はsucceeded177/partial23、8Rの各2更新は登録post前の完了だった。ただし未返却672件にactiveがないとは確認していない。これは新しい必要証拠であり、最初のPASS観測のやり直しではない。

既存review済みjob observerを変えず、callerがOUTPUT/RECIPE/JOB_SQLだけを別値にする。WHEREは元のrace/day/date対象全体を括弧で囲み、AND status IN ('queued','running')をCOUNT(*) OVERとORDER/LIMITより前に適用する。post hocに200件からfilterする方法は使わない。結果・ラベル・オッズ等の照会0、3SELECT/SET1/200上限/時刻・runtime・safe provider/cleanupを維持する。元outputと失敗producerは変更・反復しない。

active scope総数とcapを保存し、0件なら当該DB scopeにactive rowがなかったとだけ判断する。プロセス全体の生存・停止や、scope外/異形式のjobの有無は断定しない。active rowがあっても、それだけでverified waitにしない。新job起動・再起動・DBwrite/HTTP/native/fit0。

caller・計画・独立source reviewをfreezeし、一度だけ実行する。保存packetはscope/active述語がLIMIT前であること・3SQL・時点・cap/cleanupの独立検算対象。エラーは保持し診断前の再試行なし。この観測から精度/回収率や採用を判定しない。
