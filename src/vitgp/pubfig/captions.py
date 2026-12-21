# ruff: noqa: RUF001, RUF002 - Turkish captions
"""Turkish captions and manuscript metadata. ``{...}`` fields are filled from the plotted data."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


def tidy(text: str) -> str:
    """True minus signs and thin digit grouping: ``-0.1`` -> ``−0.1``, ``20000`` -> ``20 000``."""
    text = re.sub(r"(?<=[\s(])-(?=\d)", "−", text)
    return re.sub(r"(?<![\d.])(\d{2,3})(\d{3})(?!\d)", r"\1 \2", text)


@dataclass(frozen=True)
class Caption:
    """Text of one figure; all strings may contain ``str.format`` fields of the figure facts."""

    title: str
    caption: str
    purpose: str
    panels: tuple[str, ...]
    uncertainty: str
    protocol: str
    sample: str
    limits: str
    section: str
    reference: str
    paragraph: str
    importance: str = "Destekleyici"
    main: bool = True
    single: bool = False

    def fill(self, facts: dict[str, Any]) -> Caption:
        def f(value: Any) -> Any:
            if isinstance(value, str):
                return tidy(value.format(**facts))
            return tuple(f(v) for v in value) if isinstance(value, tuple) else value

        return Caption(**{k: f(v) for k, v in self.__dict__.items()})


NONE = "Belirsizlik göstergesi yok (şematik)."

CAPTIONS: dict[str, Caption] = {
    "fig01_system_architecture": Caption(
        title="Genel sistem mimarisi",
        caption="Önerilen deneysel sistemin genel mimarisi. Dondurulmuş ViT-B/16 ile bir kez "
        "çıkarılan 768 boyutlu [CLS] gömmeleri dört sınıflandırıcı ailesi tarafından paylaşılır. "
        "Model seçimi, parsimoni taraması, tohum tekrarları ve son eğitim yalnız resmî eğitim "
        "bölümünde yapılır; kalın kesikli çizgi kilitli test sınırını gösterir. Oklar işlem "
        "sırasını belirtir.",
        purpose="Paylaşılan öznitelik çıkarımını, sınıflandırıcıya özgü aşamaları ve test "
        "erişim sınırını tek bakışta göstermek.",
        panels=(
            "Üst: ortak veri ve öznitelik hattı.",
            "Sol: yalnız eğitim verisi kullanan aşamalar.",
            "Sağ: model dondurulduktan sonra yapılan tek seferlik test.",
        ),
        uncertainty=NONE,
        protocol="Protokol A, B ve C'nin tümü.",
        sample="{n_train} eğitim ve {n_test} test görüntüsü.",
        limits="Şematiktir; süre ya da hesaplama yükü oranı göstermez.",
        section="Yöntem",
        reference="Sistemin genel akışı verilmiştir ({ref}).",
        paragraph="Öznitelik çıkarımının ortak olduğu, model seçiminde test verisinin "
        "kullanılmadığı ve yapısal analizin yalnız eğitim koşularına dayandığı vurgulanmalıdır.",
        importance="Temel",
    ),
    "fig02_cifake_examples": Caption(
        title="CIFAKE eğitim örnekleri",
        caption="CIFAKE resmî eğitim bölümünden rastgele seçilmiş örnekler: (a) REAL, (b) FAKE. "
        "Her sınıftan sekiz görüntü sabit bir tohumla seçilmiştir. Özgün 32×32 piksel içerik, "
        "iyileştirme yapılmadan en yakın komşu yöntemiyle büyütülmüştür.",
        purpose="Görevin görsel zorluğunu ve düşük çözünürlüğü göstermek.",
        panels=("(a) Sekiz gerçek fotoğraf.", "(b) Sekiz yapay üretilmiş görüntü."),
        uncertainty="Uygulanmaz.",
        protocol="Yalnız resmî eğitim bölümü; test görüntüsü yoktur.",
        sample="{n} görüntü (sınıf başına 8).",
        limits="Rastgele örnekler tanıtım amaçlıdır; sınıfların istatistiksel özeti değildir ve "
        "model güvenine göre seçilmemiştir.",
        section="Veri Kümesi",
        reference="Her iki sınıftan örnekler görülmektedir ({ref}).",
        paragraph="Görüntülerin 32×32 piksel olduğu ve ViT girişi için 224×224 piksele "
        "büyütüldüğü belirtilmelidir.",
        main=False,
        single=True,
    ),
    "fig03_gp_evolutionary_workflow": Caption(
        title="Genetik programlama iş akışı",
        caption="Genetik programlamanın evrim döngüsü. Popülasyon {pop} program, {gen} nesil ve "
        "turnuva boyutu {k}'tür. Turnuva seçimi cezalı uygunluk J(T) = LogKayıp(T) + c·L(T) ile, "
        "son program ise {gen}. nesilde cezasız (ham) log-kayıp ile belirlenir. T bir ifade "
        "ağacı, L(T) düğüm sayısı, c parsimoni katsayısıdır. Gösterilen küçük ağaç şematiktir.",
        purpose="Cezalı evrimsel seçim ile ham uygunluğa dayalı son program seçimini ayırmak.",
        panels=(
            "Üst sıra: girdi, başlangıç popülasyonu, ağaç gösterimi, yürütme ve sigmoid.",
            "Orta sıra: uygunluk, sayısal geçerlilik denetimi, durma koşulu ve turnuva.",
            "Alt sıra: genetik operatörler, yeni nesil ve son program.",
        ),
        uncertainty=NONE,
        protocol="Tüm GP koşularında aynı ayarlar.",
        sample="Uygulanmaz.",
        limits="Kopyalama olasılığı ({p_reproduction:.2f}) diğer operatörlerin toplamının 1'e "
        "tamamlayıcısıdır.",
        section="Yöntem",
        reference="GP döngüsü ve iki farklı seçim ölçütü özetlenmiştir ({ref}).",
        paragraph="Parsimoni cezasının yalnız turnuvalarda etkili olduğu, son programın ham "
        "log-kayba göre seçildiği açıklanmalıdır.",
        importance="Temel",
    ),
    "fig04_symbolic_expression_tree": Caption(
        title="Evrimleşmiş gerçek bir ifade ağacı",
        caption="Parsimoni taramasından alınmış gerçek bir GP programı (c = {c:g}, Protokol A, dış "
        "kat {fold}, tohum T{rep}): {nodes} düğüm, derinlik {depth}, {features} farklı koordinat. "
        "Program, grubunun medyan uzunluğuna ({median:g} düğüm) en yakın olma ölçütüyle ve "
        "başarımdan bağımsız seçilmiştir. Kareler standartlaştırılmış ve 0.1 ile ölçeklenmiş ViT "
        "koordinatlarını gösterir; indisler sıfırdan başlar.",
        purpose="Sembolik gösterimin ne kadar okunabilir olduğunu gerçek bir programla göstermek.",
        panels=(
            "Ağacın tamamı (alt ağaç seçilmemiştir).",
            "Sol alt: kesin cebirsel sadeleştirme.",
            "Sağ alt: programın kimliği ve boyutu.",
        ),
        uncertainty="Uygulanmaz.",
        protocol="Protokol A, yalnız eğitim verisi (parsimoni taraması).",
        sample="1 program (100 tarama koşusundan).",
        limits="Tek program tüm programları temsil etmez. Koordinatların görsel bir anlamı "
        "olduğu gösterilmemiştir. Doğrusal olan skordur; olasılık sigmoid(f) ile elde edilir.",
        section="Bulgular: Sembolik yapı",
        reference="Tarama koşularından alınan bir program gösterilmiştir ({ref}).",
        paragraph="Ağacın {nodes} düğümüne karşın yalnız {features} koordinatın tamsayı "
        "ağırlıklı toplamına indirgendiği belirtilmelidir.",
        importance="Temel",
    ),
    "fig05_evaluation_protocols": Caption(
        title="Değerlendirme protokolleri",
        caption="Değerlendirme protokolleri. (a) Beş dış ve üç iç katlı çapraz doğrulama "
        "(Protokol A). (b) Tam kopya gruplarını bölmeyen Protokol C; {groups} çiftin {spanning} "
        "tanesi Protokol A'da farklı dış katlara düşer. (c) Son eğitim ve tek seferlik resmî "
        "test. Protokol B, aynı tahminlerin eğitimle tam örtüşen 378 görüntü çıkarılmış alt "
        "kümesidir; bağımsız bir test kümesi değildir.",
        purpose="Üç protokolün veri kullanımını ve test sınırını açıklamak.",
        panels=(
            "(a) İç içe çapraz doğrulama.",
            "(b) Kopya grubu farkındalıklı bölme (şematik).",
            "(c) Son seçim, eğitim, dondurma ve test.",
        ),
        uncertainty=NONE,
        protocol="Protokol A, B ve C.",
        sample="100 000 eğitim, 20 000 test (Protokol B: 19 622).",
        limits="Panel b'deki işaretler kuralı gösterir; gerçek görüntüleri temsil etmez.",
        section="Yöntem: Deneysel tasarım",
        reference="Kullanılan üç değerlendirme protokolü gösterilmiştir ({ref}).",
        paragraph="Ön işlemenin yalnız eğitim katlarında uydurulduğu ve Protokol C'nin yalnız "
        "eğitim verisi üzerinde bir duyarlılık analizi olduğu yazılmalıdır.",
        importance="Temel",
    ),
    "fig06_final_test_performance": Caption(
        title="Resmî test başarımı",
        caption="Resmî test kümesinde (Protokol A, n = {n_test}) sınıflandırma başarımı. (a) Tam "
        "ölçekte ROC-AUC. (b) Temel modeller ve (c) beş GP modeli için %95 bootstrap güven "
        "aralıkları; b ve c panellerinin eksenleri farklıdır. (d) Diğer ölçütler. GP değerleri "
        "ayrı değerlendirilen beş modelin ortalamasıdır, topluluk (ensemble) modeli değildir; "
        "d panelindeki çubuklar tohumlar arası standart sapmadır.",
        purpose="Dört model ailesinin nihai başarımını karşılaştırmak.",
        panels=(
            "(a) ROC-AUC: MLP {mlp_point:.4f}, LinearSVC {linear_svm_point:.4f}, RF "
            "{rf_point:.4f}, GP ortalaması {gp_point:.4f}.",
            "(b) Temel modeller, yakın plan.",
            "(c) GP tohumları T0–T4 ve ortalamaları.",
            "(d) Doğruluk, F1, kesinlik, duyarlılık ve dengeli doğruluk.",
        ),
        uncertainty="b, c: test görüntüleri üzerinde katmanlı bootstrap (2000 yineleme) %95 "
        "aralığı. d: beş GP tohumu arasında standart sapma (SS); temel modeller tek tohumludur.",
        protocol="Protokol A, resmî test.",
        sample="{n_test} görüntü; GP için 5, diğerleri için 1 model.",
        limits="Bootstrap aralıkları yalnız test örneklemesini kapsar; eğitim tohumu "
        "belirsizliği (GP: SS = {gp_sd:.4f}) ayrı gösterilmiştir.",
        section="Bulgular: Sınıflandırma başarımı",
        reference="Resmî test sonuçları karşılaştırılmıştır ({ref}).",
        paragraph="GP'nin bu bütçede temel modellerin belirgin biçimde gerisinde kaldığı açıkça "
        "yazılmalı; aynı değerler tablo olarak da veriliyorsa d paneli çıkarılabilir.",
        importance="Temel",
    ),
    "fig07_roc_curves": Caption(
        title="ROC eğrileri",
        caption="Resmî test kümesinde ROC eğrileri: (a) tam aralık, (b) düşük yanlış pozitif "
        "bölgesi. İnce çizgiler beş ayrı GP modelidir; kalın GP çizgisi bu eğrilerin ortak YPO "
        "ızgarasındaki betimsel ortalamasıdır ve eğitilmiş bir sınıflandırıcıya ait değildir. "
        "GP için verilen {gp_mean:.4f}, beş ayrı AUC değerinin ortalamasıdır.",
        purpose="Modelleri eşikten bağımsız olarak ve düşük yanlış alarm bölgesinde "
        "karşılaştırmak.",
        panels=(
            "(a) Tam aralık ve rastgele sınıflandırıcı köşegeni.",
            "(b) YPO ≤ 0.1; YPO = 0.01 için DPO: MLP {tpr01_mlp:.3f}, LinearSVC "
            "{tpr01_linear_svm:.3f}, RF {tpr01_rf:.3f}, GP ortalaması {tpr01_gp:.3f}.",
        ),
        uncertainty="GP tohum değişkenliği beş ayrı eğriyle gösterilir (AUC "
        "{gp_min:.4f}–{gp_max:.4f}); güven bandı çizilmemiştir.",
        protocol="Protokol A, resmî test; saklanmış tahmin skorları.",
        sample="20 000 görüntü (sınıf başına 10 000).",
        limits="Ortalama eğri 1001 eşit aralıklı YPO noktasında düşey ortalamadır. Betimsel "
        "ortalama eğrinin alanı ({auc_of_mean_curve:.4f}) ayrıca kaydedilmiştir.",
        section="Bulgular: Sınıflandırma başarımı",
        reference="Eşikten bağımsız karşılaştırma için ROC eğrileri verilmiştir ({ref}).",
        paragraph="Düşük YPO bölgesindeki farkın AUC farkından daha büyük göründüğü, b paneline "
        "atıfla belirtilebilir.",
        importance="Temel",
    ),
    "fig08_confusion_matrices": Caption(
        title="Karışıklık matrisleri",
        caption="Resmî test kümesinde karışıklık matrisleri. (a)–(c) Temel modeller; (d) beş GP "
        "modelinin satır oranlarının ortalaması (tek bir sınıflandırıcının matrisi değildir); "
        "(e)–(i) beş GP modeli. Parantez içindeki yüzdeler gerçek sınıfa göre normalleştirilmiştir "
        "ve tüm panellerde aynı gri ölçek kullanılmıştır.",
        purpose="Hata türlerinin (yanlış alarm, kaçırma) dağılımını göstermek.",
        panels=(
            "(a)–(c) MLP, LinearSVC, RF: adet ve yüzde.",
            "(d) GP ortalama oranları: REAL %{gp_tnr:.1f}, FAKE %{gp_tpr:.1f} doğru.",
            "(e)–(i) GP T0–T4: adet ve yüzde.",
        ),
        uncertainty="Belirsizlik göstergesi yok; tohum değişkenliği e–i panellerinden okunur.",
        protocol="Protokol A, resmî test; sabit 0.5 olasılık ya da 0 karar eşiği.",
        sample="Sınıf başına 10 000 görüntü.",
        limits="Eşikler ayarlanmamıştır; yuvarlama nedeniyle yüzdeler 100'e tamamlanmayabilir.",
        section="Bulgular (ek malzeme)",
        reference="Hata dağılımları ayrıntılı olarak verilmiştir ({ref}).",
        paragraph="Hataların iki sınıf arasında yaklaşık dengeli olduğu belirtilebilir.",
        main=False,
    ),
    "fig09_parsimony_pareto": Caption(
        title="Parsimoni ve doğruluk–karmaşıklık ödünleşimi",
        caption="Parsimoni katsayısının etkisi (Protokol A, katsayı başına 5 kat × 5 tohum). (a) "
        "ROC-AUC: noktalar tek koşular, kısa çizgiler kat ortalamaları, siyah işaretler beş kat "
        "ortalaması ± SS. (b) Program uzunluğu: medyan ve çeyrekler arası aralık (ÇAA). (c) "
        "Ödünleşim: büyük işaretler grup özetleri, çizgi tek koşuların Pareto sınırıdır. "
        "(d) Derinlik ve koordinat sayıları: medyan ve ÇAA.",
        purpose="Program boyutu azaldıkça başarımın nasıl değiştiğini göstermek (RQ2).",
        panels=(
            "(a) Ortalama ROC-AUC: {auc0:.4f}, {auc1:.4f}, {auc2:.4f}, {auc3:.4f}.",
            "(b) Medyan uzunluk: {nodes0:g}, {nodes1:g}, {nodes2:g}, {nodes3:g} düğüm.",
            "(c) Tek koşuların {n_front} tanesi Pareto sınırındadır; dört grup özeti de "
            "baskılanmaz.",
            "(d) Etkin koordinat sayısı yalnız tam doğrusal programlar içindir.",
        ),
        uncertainty="a: beş kat ortalamasının standart sapması (güven aralığı değildir). b, d: "
        "ÇAA.",
        protocol="Protokol A, yalnız eğitim verisi; seçim için kullanılmamıştır.",
        sample="100 koşu; 25 koşu bağımsız veri kümesi değildir.",
        limits="Farklı katların doğrulama kümeleri farklıdır; c panelindeki tek koşu sınırı "
        "betimseldir ve eşleştirilmiş bir karşılaştırma değildir.",
        section="Bulgular: Doğruluk–karmaşıklık ödünleşimi",
        reference="Parsimoni katsayısının başarım ve boyut üzerindeki etkisi "
        "özetlenmiştir ({ref}).",
        paragraph="c = 0 ile 0.0001 arasındaki küçük fark, 0.001'de belirgin küçülme ve 0.003'te "
        "belirgin başarım kaybı metinde nicel olarak verilmelidir.",
        importance="Temel (merkezî bulgu)",
    ),
    "fig10_evolutionary_convergence": Caption(
        title="Evrimsel ilerleme ve program büyümesi",
        caption="Dört parsimoni katsayısı için 30 nesil boyunca evrim (Protokol A taraması). "
        "Çizgiler 25 koşunun medyanı, bantlar çeyrekler arası aralıktır. (a) En iyi ve (b) "
        "popülasyon ortalaması ham log-kayıp; (c) ortalama ve (d) en iyi program uzunluğu; (e) "
        "medyan uzunluk–uygunluk yörüngesi (işaretler: nesil 10, 20, 30); (f) son beş nesildeki "
        "iyileşme (çizgi: medyan). Uygunluk değerleri parsimoni cezası içermez.",
        purpose="Uygunluk iyileşmesi ile program büyümesinin birlikte nasıl ilerlediğini "
        "göstermek.",
        panels=(
            "(a) Medyan en iyi log-kayıp 1. nesilde {start0:.3f}; 30. nesilde sırasıyla "
            "{best0:.3f}, {best1:.3f}, {best2:.3f}, {best3:.3f}.",
            "(b) Ortalama ham uygunluk (logaritmik eksen).",
            "(c) 30. nesilde medyan ortalama uzunluk: {len0:.0f}, {len1:.0f}, {len2:.0f}, "
            "{len3:.0f} düğüm.",
            "(d) En iyi programın uzunluğu.",
            "(e) Büyüme–uygunluk yörüngesi.",
            "(f) 100 koşunun {late_positive} tanesinde 25. nesle göre iyileşme sürmüştür.",
        ),
        uncertainty="Bantlar ÇAA'dır; güven aralığı değildir.",
        protocol="Protokol A, yalnız eğitim verisi.",
        sample="Katsayı başına 25 koşu, 30 kayıtlı nesil; değerler yumuşatılmamıştır.",
        limits="30. nesilde iyileşme çoğu koşuda sürdüğünden yakınsama iddia edilmez. Elitizm "
        "kullanılmadığından en iyi uygunluk nesiller arasında kötüleşebilir.",
        section="Bulgular: Evrimsel davranış",
        reference="Evrim boyunca uygunluk ve program boyutu izlenmektedir ({ref}).",
        paragraph="Sınırlı nesil sayısının GP başarımı için olası ama kanıtlanmamış bir açıklama "
        "olduğu yazılmalıdır.",
        importance="Temel",
    ),
    "fig11_seed_stability": Caption(
        title="Rastgele tohum kararlılığı",
        caption="Eğitim tohumuna duyarlılık. (a) Aynı kattaki beş tohumun kat ortalamasından "
        "sapması; (b) kat içi (dolu) ve katlar arası (boş) standart sapma; (c) resmî testte beş "
        "GP modeli, %95 bootstrap aralıkları ve ortalama (kesikli); (d) GP'nin Protokol A ve C'de "
        "kat ve tohum bazında sonuçları (çizgi: kat ortalaması); (e) Protokol A, kat 0'da seçilen "
        "yapılandırmanın tohumları arasında koordinat kümesi Jaccard benzerliği (n: koordinat "
        "sayısı); (f) taramadaki tüm kat içi tohum çiftleri (çizgi: ortalama).",
        purpose="Evrimsel sonuçların kararlılığını temel modellerle karşılaştırmak (RQ3).",
        panels=(
            "(a) GP sapmaları MLP ve RF'ye göre çok daha büyüktür.",
            "(b) Kat içi SS: GP(A) {gpA_within:.4f}, GP(C) {gpC_within:.4f}, MLP "
            "{mlpA_within:.4f}, RF {rfA_within:.4f}.",
            "(c) Ortalama {test_mean:.4f}, tohumlar arası SS {test_sd:.4f}.",
            "(d) A ve C katları birbirine karşılık gelmez.",
            "(e) Sabit kuralla seçilen kat 0.",
            "(f) Grup ortalamaları {jac_lo:.3f}–{jac_hi:.3f}.",
        ),
        uncertainty="b: beş tohum üzerinden SS (katlar üzerinde ortalama) ve beş kat ortalamasının "
        "SS'si. c: yalnız test örneklemesini kapsayan %95 aralık.",
        protocol="Protokol A ve C (eğitim verisi); c paneli resmî test.",
        sample="GP, MLP ve RF için kat başına 5 tohum; son testte 5 GP modeli.",
        limits="Tohumlar bağımsız veri kümeleri değildir. Tohum tekrarları 0 numaralı tohumla "
        "yapılan yapılandırma seçimine koşulludur.",
        section="Bulgular: Kararlılık",
        reference="Tohum kaynaklı değişkenlik incelenmiştir ({ref}).",
        paragraph="GP'de kat içi tohum değişkenliğinin katlar arası değişkenlikten büyük olduğu ve "
        "farklı tohumların neredeyse ayrık koordinat kümeleri kullandığı belirtilmelidir.",
        importance="Temel",
    ),
    "fig12_symbolic_structure": Caption(
        title="Sembolik doğrusallık ve seyreklik",
        caption="Taramadaki 100 programın yapısı. (a) Kesin sadeleştirmeyle doğrusal olduğu "
        "gösterilen skor ifadeleri; (b) operatör payları (üstteki yüzde: toplama, çıkarma ve "
        "işaret değiştirme); (c) doğrusal olmayan operatör içeren programlar; (d) sözdizimsel ve "
        "sadeleştirme sonrası etkin koordinat sayısı (medyan, ÇAA); (e) doğrusal programlarda "
        "sıfırdan farklı tamsayı katsayıların dağılımı; (f) 25 programda kullanılan farklı "
        "koordinatlar. Doğrusallık skora ilişkindir; olasılık sigmoid(skor) ile hesaplanır.",
        purpose="GP'nin bu ayarlarda çoğunlukla seyrek, tamsayı katsayılı doğrusal skorlar "
        "ürettiğini göstermek (keşifsel).",
        panels=(
            "(a) {lin0}/25, {lin1}/25, {lin2}/25, {lin3}/25 program tam doğrusaldır.",
            "(b) Toplamsal pay: %{add0:.1f}, %{add1:.1f}, %{add2:.1f}, %{add3:.1f}.",
            "(c) Doğrusal olmayan operatör, a panelindeki doğrusal olmayan programlarda bulunur.",
            "(d) Medyan etkin koordinat: {eff0:g}, {eff1:g}, {eff2:g}, {eff3:g}.",
            "(e) En büyük mutlak katsayı {coef_max}; 100 programda toplam {constants} sabit "
            "terminal.",
            "(f) Farklı koordinat: {used0}, {used1}, {used2}, {used3} (768 içinde).",
        ),
        uncertainty="d: ÇAA. Diğer paneller sayım ya da paydır.",
        protocol="Protokol A, yalnız eğitim verisi; keşifsel analiz.",
        sample="Katsayı başına 25 program; d (etkin) ve e yalnız tam doğrusal programlar.",
        limits="Operatör sıklığı GP'nin neden bu yapıları seçtiğini açıklamaz. Koordinatların "
        "insan tarafından anlaşılır görsel kavramlara karşılık geldiği gösterilmemiştir; "
        "incelenebilirlik, anlamsal açıklanabilirlik demek değildir.",
        section="Bulgular: Sembolik yapı",
        reference="Programların yapısal özellikleri verilmiştir ({ref}).",
        paragraph="En güçlü parsimonide tüm skorların tam doğrusal olduğu, bunun analiz sonrası "
        "eklenen keşifsel bir bulgu olduğu belirtilmelidir.",
        importance="Temel (merkezî bulgu)",
    ),
    "fig13_duplicate_sensitivity": Caption(
        title="Tam kopya duyarlılığı",
        caption="Tam kopyalara duyarlılık. (a) Kopya ve örtüşme sayıları. (b) Protokol C eksi "
        "Protokol A ortalama çapraz doğrulama ROC-AUC farkı; gri çubuk Protokol A'da katlar arası "
        "± SS. (c) 378 örtüşen test görüntüsü çıkarıldığında (B − A) ROC-AUC farkı; gri çubuk "
        "Protokol A'nın %95 bootstrap aralığının yarı genişliği. (d) Örtüşen (çubuk) ve diğer "
        "(dikey çizgi) FAKE görüntülerde hata oranı.",
        purpose="Tam kopyaların sonuçları ne ölçüde değiştirdiğini betimlemek (RQ4).",
        panels=(
            "(a) {images} kopyası olan eğitim görüntüsü, {groups} çift, "
            "{groups_spanning_A_folds} bölünen çift, {test_overlap} test örtüşmesi.",
            "(b) MLP {ca_mlp:+.4f}, LinearSVC {ca_linear_svm:+.4f}, RF {ca_rf:+.4f}, GP T0 "
            "{ca_gp:+.4f}, GP beş tohum {ca_gp5:+.4f}.",
            "(c) MLP {ba_mlp:+.4f}, LinearSVC {ba_linear_svm:+.4f}, RF {ba_rf:+.4f}, GP "
            "{ba_gp_min:+.4f} ile {ba_gp_max:+.4f} arası.",
            "(d) Yanlış sınıflandırılan örtüşme: MLP {err_mlp}, LinearSVC {err_linear_svm}, "
            "RF {err_rf}, GP {err_gp_min}–{err_gp_max} (378 içinde).",
        ),
        uncertainty="Gri çubuklar yalnız ölçek içindir; farkların güven aralığı değildir.",
        protocol="b: Protokol A ve C (eğitim). c, d: Protokol A ve B (resmî test).",
        sample="b: 5'er kat; c: 20 000 ve 19 622 görüntü; d: 378 ve 9 622 FAKE görüntü.",
        limits="Küçük farklar istatistiksel eşdeğerlik ya da ezberleme kanıtı değildir. A ve C "
        "katları eşleşmez. 378 örtüşmenin tümü FAKE olduğundan Protokol B sınıf dengesini "
        "değiştirir. Yakın kopyalar incelenmemiştir.",
        section="Bulgular: Kopya duyarlılığı",
        reference="Tam kopyaların etkisi betimsel olarak incelenmiştir ({ref}).",
        paragraph="Temel modellerde en büyük düşüşün RF'de gözlendiği, tek tohumlu GP farkının beş "
        "tohum ortalamasında yön değiştirdiği nedensellik iddiası olmadan yazılmalıdır.",
    ),
    "fig14_computational_cost": Caption(
        title="Hesaplama maliyeti ve model boyutu",
        caption="Hesaplama maliyeti (yatay eksenler a–d'de logaritmik; sayılar ortalamadır). (a) "
        "100 000 örnekle son eğitim süresi; (b) 20 000 örnek için çıkarım süresi ve (c) süreç "
        "ağacının tepe belleği, Protokol A dış katlarında 80 000 örnekle eğitilen modellerde "
        "ölçülmüştür; (d) son modelin serileştirilmiş boyutu; (e) aşamaların toplam duvar saati. "
        "a–d panelleri ortak ViT öznitelik çıkarımını içermez.",
        purpose="Eğitim, çıkarım, bellek ve depolama maliyetlerini ayrı ayrı göstermek.",
        panels=(
            "(a) MLP {final_fit_s_100k_mlp:.0f} s, LinearSVC {final_fit_s_100k_linear_svm:.0f} "
            "s, RF {final_fit_s_100k_rf:.0f} s, GP {final_fit_s_100k_gp:.0f} s.",
            "(b) Çapraz doğrulama ölçümü; son değerlendirmede süre kaydedilmemiştir.",
            "(c) Çapraz doğrulama birimi başına tepe RAM.",
            "(d) GP {final_model_size_mib_gp:.2f} MiB, RF {final_model_size_mib_rf:.0f} MiB.",
            "(e) ViT çıkarımı {vit_h:.2f} saat (GPU); S1–S5 toplamı {cv_h:.1f} saat. Yeniden "
            "kullanılan {reused} birim sıfır süre sayılmıştır.",
        ),
        uncertainty="a, d: GP için beş ayrı model; b, c: beş dış kat. Hata çubuğu yoktur.",
        protocol="a, d: son eğitim. b, c: Protokol A iç içe çapraz doğrulama.",
        sample="a, d: GP 5, diğerleri 1 model; b, c: aile başına 5 ölçüm.",
        limits="Tek bir dizüstü bilgisayarda ölçülmüştür; iş parçacığı ayarları farklıdır (GP ve "
        "LinearSVC 1, MLP 4, RF 4). Son modeller tek süreçte eğitildiğinden model başına son RAM "
        "bilinmemektedir. GP genel olarak daha verimli değildir: modeli küçük, eğitimi en "
        "yavaştır.",
        section="Bulgular: Hesaplama maliyeti (ek malzeme)",
        reference="Hesaplama maliyetleri özetlenmiştir ({ref}).",
        paragraph="GP'nin en küçük modellerden birini ürettiği, ancak en uzun eğitim süresini "
        "gerektirdiği birlikte belirtilmelidir.",
        main=False,
    ),
    "figS1_paired_differences": Caption(
        title="GP ile temel modeller arasındaki eşli farklar",
        caption="GP eksi temel model ROC-AUC farkları. (a) Eşleştirilmiş dış katlar: Nadeau–Bengio "
        "düzeltmeli %95 aralıklar; dikey çizgiler kat farklarıdır. (b) Resmî test: eşli bootstrap "
        "%95 aralıkları (GP: beş modelin ortalaması).",
        purpose="Farkların kat ve test örneklemesi belirsizliğine göre büyüklüğünü göstermek.",
        panels=("(a) Protokol A (dolu) ve C (boş).", "(b) Protokol A (dolu) ve B (boş)."),
        uncertainty="%95 güven aralıkları; keşifseldir.",
        protocol="Protokol A, B ve C.",
        sample="a: 5 kat; b: 20 000 ve 19 622 görüntü.",
        limits="Beş kat ilişkilidir; bootstrap eğitilmiş modellere koşulludur.",
        section="Ek malzeme",
        reference="Eşli farklar verilmiştir ({ref}).",
        paragraph="Aralıkların keşifsel olduğu belirtilmelidir.",
        importance="İsteğe bağlı",
        main=False,
    ),
    "figS2_fold_distributions": Caption(
        title="Dış kat ROC-AUC dağılımları",
        caption="İç içe çapraz doğrulamada dış kat ROC-AUC değerleri (tohum 0): Protokol A (dolu) "
        "ve C (boş). Çizgiler beş kat ortalamasıdır; panellerin düşey eksenleri farklıdır.",
        purpose="Kat bazında ham sonuçları göstermek.",
        panels=("(a) MLP, (b) LinearSVC, (c) RF, (d) GP.",),
        uncertainty="Hata çubuğu yok; beş katın tümü gösterilmiştir.",
        protocol="Protokol A ve C.",
        sample="Panel başına 2 × 5 kat.",
        limits="A ve C katları eşleşmez.",
        section="Ek malzeme",
        reference="Kat bazında sonuçlar verilmiştir ({ref}).",
        paragraph="Tablo verilmişse bu şekle gerek yoktur.",
        importance="İsteğe bağlı",
        main=False,
    ),
}
