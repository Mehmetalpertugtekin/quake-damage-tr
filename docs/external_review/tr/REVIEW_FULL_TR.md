# quake-damage-tr incelemesi (main, commit 01e56f8)

*`main` ağacının tamamını 01e56f8 commit'inde inceledik. Commit numarası yalnızca incelediğimiz sürümü gösterir. Bir fark (diff) değildir. Bu incelemeyi siz istediniz. Biz de işinize yarasın diye yazdık. Her bulgu, konunun README'de zaten yazıp yazmadığını belirtir. Her bulgu, düzeltmenin maliyetini de söyler.*

## Bu incelemede kullandığımız terimler

- **Yanlış alarm oranı.** Sağlam binalar içinde modelin "yıkıldı" dediklerinin payı. Metinde bu pay için kısaca "yanlış alarm" yazıyoruz.
- **Duyarlılık (recall).** Yıkılmış binalar içinde modelin "yıkıldı" dediklerinin payı.
- **Kesinlik.** Modelin "yıkıldı" kararları içinde doğru olanların payı.
- **AUC.** Sıralama başarısını ölçen bir puan. Yıkılmış bir binanın sağlam bir binadan daha yüksek puan alma olasılığıdır. 0.5 değeri şans düzeyidir. 1.0 değeri kusursuzdur. AUC'yi tek bir sahnenin içinde hesaplıyoruz. Böylece sahneler arası farklar değeri etkilemez. AUC, yıkılmış binaları sağlam binalarla karşılaştırır. Hasarlı binaları hesaba katmaz.
- **Karar kuralı.** Model çıktısını her bina için tek bir sınıfa çeviren yerleşik kural. Bu kural, binanın pikselleri arasında çoğunluk oyu alır.
- **Çalışma noktası.** Karar kuralının verdiği yanlış alarm oranı ve duyarlılık.
- **Sahne.** Tek seferde çekilmiş tek bir uydu görüntüsü şeridi. Veride on sahne var.
- **Karo.** 1024 x 1024 piksellik tek bir kesit. Veride 1,113 karo var.
- **Havuz ve test.** Coğrafi ayrımın iki yarısı. İnce ayar karoları havuz yarısından gelir. Test yarısı puanlama içindir.
- **D1, D3 ve D4.** D1, yalnızca xBD ile eğitilmiş modeldir. D3, D1'in 200 Türkiye karosuyla ince ayarlı halidir. D4, xBD ile eğitilmiştir ve hafif hasarı sağlam sayar.
- **Sıfır atış (zero-shot).** Türkiye'den hiçbir eğitim etiketi görmemiş model.
- **Tohum (seed).** Tek bir eğitim koşusunun rastgele seçimlerini başlatan sayı. Farklı tohumlar farklı modeller verir.
- **Çekiliş.** İnce ayar karolarının bir kez rastgele seçilmesi.
- **Leave-one-scene-out (bir sahneyi dışarıda bırakma).** Bir sahneyi dışarıda tutuyoruz. Diğer sahnelerin karolarıyla ince ayar yapıyoruz. Yalnızca dışarıda tuttuğumuz sahneyi puanlıyoruz.
- **Hizalama (registration).** Olay sonrası görüntüyü, olay öncesi görüntüyle örtüşecek biçimde kaydıran adım.
- **Özgün çözünürlük (native resolution).** Sensörün piksel boyutu. Karolar 0.31 ile 0.36 m'lik bir ızgara kullanır. Bazı sensörlerin özgün pikseli daha kabadır.
- **WV02, WV03 ve GE01.** Verideki üç uydu sensörünün adları.
- **R.** Grad-CAM kaymaları için 0 ile 1 arasında bir sayı. 0'a yakın değer, kaymaların ortak bir yönü olmadığını gösterir. 1'e yakın değer, kaymaların aynı yönü gösterdiğini belirtir.
- **Grad-CAM.** Modelin nereye baktığını gösteren bir yöntem.
- **BatchNorm uyarlaması.** Etiket kullanmayan bir adım. Modelin içindeki görüntü istatistiklerini yeniden hesaplar.

## 1. Özet

**Güçlü yanlar.** Bu proje çoğu projeden daha açık.

- Ayrımı kaydetmişsiniz. Biz de birebir yeniden kurabildik.
- Bina bazındaki tabloları, modelleri ve SHA-256 özetlerini yayımlamışsınız. İncelememizin büyük kısmını bu sayede yapabildik.
- Hizalama ne etiket ne de model çıktısı kullanıyor.
- Bootstrap hesapları eşli ve birebir yeniden üretilebiliyor.
- Kural tabanlı referansa adil bir şans vermişsiniz.

Kendi yönteminizin aleyhine olan sonuçları da yayımlamışsınız.

- Ham hizalama koşusunda sahne başına tek kayma, karo bazındaki yöntemden daha iyi çıkıyor (README L54 ile 58 arası).
- Kontrol noktalarının zayıf sonucu README'de yer alıyor (L61 ile 63 arası).
- Zero-shot yeniden puanlama farkı README'de yer alıyor (L44 ile 45 arası).
- Bir kapsam hassasiyet analizi yayımlamışsınız.
- Kontrol noktalarının başarısız ilk turunu `*_v1_unchecked` adıyla commit etmişsiniz.

Belgelerinizdeki yaklaşık 210 sayıyı commit edilmiş dosyalarınızla karşılaştırdık. Bunların yaklaşık 190'ı tuttu. Ana sonuç tablosunda aritmetik hata yok.

**Geliştirilmesi gerekenler.** Sorularımız, sayıların ne anlama geldiğiyle ilgili.

- Ana iddialar için etkin örneklem yedi test sahnesidir.
- Tek bir sahne, 501 yıkılmış binanın 340'ını içeriyor.
- Açının etkisi sensör, özgün çözünürlük ve kasabayla karışıyor. On sahne bu etkenleri ayıramaz.
- Hizalama araması, en önemli sahnede sınırına dayanıyor.
- Sonuçları açıklayan birkaç iddia, kanıtın desteklediğinden daha güçlü. Bunlar açı, Grad-CAM, etiket kuralı ve hizalama kazancı iddiaları. Yine de README'nin ana metni bunların bazılarında zaten temkinli.

**Yazar için tek mesaj.** Çalışmanızın yönü sağlam. Sonuçları sahne bazında gösterin. Etki büyüklüklerini aralık olarak verin. Açı, Grad-CAM ve hizalama iddialarını hipotez olarak ele alın.

**Neyi çalıştırdık, neyi çalıştırmadık.** Karo paketini herkese açık verilerden yeniden kurduk. Yayımladığınız modeller, yayımlanan kararları yeniden üretiyor.

Aşağıdaki kontrolleri kiralık bir GPU makinesinde (2×RTX 4090) çalıştırdık. Ayrıntılar Ek D ve Ek E'de.

- Hizalama kontrolleri ve eşli sahne kontrolleri.
- Bir çözünürlük kontrolü.
- Bir yeniden eğitim çalışması. Şu parçalardan oluşuyor:
  - D1'i beş kez, D4'ü dört kez yeniden eğittik.
  - D1 temel modellerinden ikisine ince ayar yaptık. Her temel model için 12 rastgele ve 12 tabakalı çekiliş kullandık.
  - Tek bir temel modelde 12 dondurulmuş kodlayıcı (encoder) çekilişi ve 30 etiket verimliliği çekilişi çalıştırdık.
  - 60 leave-one-scene-out koşusu yaptık.
  - Etiketsiz uyarlamayı çalıştırdık.

Not defterlerinizin kendisini çalıştırmadık. Docker elimizde yoktu. Bu yüzden kapsayıcının (container) davranışını dosyalara bakarak değerlendirdik. Yeniden üretemediğimiz maddeler Ek B'de listeli. İnceleme boyunca bu maddeleri tahmin ya da şüphe olarak işaretliyoruz.

**Yeniden eğitim çalışmasının en önemli yeni sonuçları (F8 ile F10 arası).** Ana zero-shot sayıları tek bir eğitim koşusundan geliyor. Bu sayılar yüzde 37.7 yanlış alarm ve 0.70 duyarlılık.

Zero-shot modeli sizin tarifinizle beş kez yeniden eğittik. xBD test puanı, sizin puanınızın ±0.02 çevresinde kalıyor. Beş zero-shot model yüzde 20 ile 33 arasında yanlış alarm veriyor. Ortalama yüzde 26. Duyarlılık 0.49 ile 0.72 arasında. Sıralama başarısı çok daha az değişiyor. Sahne içi AUC 0.67 ile 0.73 arasında.

Sizin yüzde 37.7 değeriniz, beş koşumuzun en yükseğinden 4.8 puan yüksek. Beş koşunun ortalamasının yaklaşık 2 standart sapma (SD) üstünde. Bu yüksek bir değer, ama beş koşu için yine de olası.

Yalnızca tohumu farklı olan koşular arasındaki oynama, yanlış alarmda 13 puan ve duyarlılıkta 0.23. Bu oynama, README'nizde ince ayarın getirdiği duyarlılık değişiminden büyük. O değişim 0.17. Oynama, README'nizdeki hizalama kazancından da büyük. README'nizdeki D1 ile D4 farkının da yarısından fazla. O fark 21.5 puan.

Yeniden eğittiğimiz temel modellerden ikisine ince ayar yaptık. Bunlar, zero-shot yanlış alarmı en düşük olan iki model. Bu iki temel modelde ince ayar, duyarlılığı düşürmeden yanlış alarmı yaklaşık 2.3 ile 2.4 kat azaltıyor. Bu, ince ayarın hiç görmediği sahnelerde de geçerli. Leave-one-scene-out koşuları bunu gösteriyor. Sonuç iki temel modelde de tekrarlanıyor. Önemli bir istisna var: 43.6 derecelik sahne.

Koşularımız, etiket kuralına dayanan açıklamayı (D4) tekrarlamıyor. Yeniden eğitilmiş dört D4 modeli yüzde 29 ile 44 arasında yanlış alarm veriyor. Ortalama yüzde 36. Bu, beş D1 modelinin ortalamasından yüksek. O ortalama yüzde 26. Yani D4 daha düşük değil.

## 2. Ana bulgular

Her bulgu, ne bulduğumuzu ve README'nin bu konuda zaten ne söylediğini belirtir. Ayrıca düzeltmeyi ve maliyetini verir. Önem derecesini, tek öğrencinin tek bir olay üzerine yaptığı bir bitirme projesine göre belirledik.

### F1. Duyarlılık ve sıralama ana sonuçları tek bir sahneye bağlı, ama yanlış alarm sonucu bağlı değil. (Yüksek öncelik)
- `10300500D9F8CC00` sahnesinin bakış açısı 43.6 derece. Bu sahne yalnızca test yarısında. Test yarısındaki 501 yıkılmış binanın 340'ı bu sahnede.
- Bu sahne olmadan zero-shot yanlış alarm yüzde 37.7'den yüzde 24.5'e iniyor. Zero-shot duyarlılık 0.70'ten 0.53'e iniyor. İnce ayarlı duyarlılık 0.53'ten 0.26'ya iniyor. 0 numaralı çekilişte ince ayarlı duyarlılık 0.59'dan 0.29'a iniyor.
- İnce ayarlı yanlış alarm, 3 çekilişin hepsinde 7 test sahnesinin tamamında düşüyor. Daha önce görülmemiş 43.6 derecelik sahne de buna dahil. Orada üç çekilişin ortalaması yüzde 66.9'dan yüzde 19.9'a düşüyor. Yayımlanan model 0 numaralı çekiliş. Bu modelde değer yüzde 66.9'dan yüzde 29.9'a düşüyor. Yani yanlış alarmdaki yön sağlam.
- Açı dilimlerine göre ince ayarlı duyarlılık 0.32, 0.20 ve 0.64. Aynı dilimlerde zero-shot duyarlılık 0.46, 0.50 ve 0.79. Model kartındaki açı tablosu yalnızca yanlış alarmı gösteriyor.
- Demonun kendisi bazı karoları güvenilir diye işaretliyor. Bu karolarda 139 yıkılmış bina var. Bu karolarda duyarlılık ince ayarlı modelde 0.25, zero-shot modelde 0.49. Yıkılmış binaların yüzde 72'si, demonun güvenilmez diye işaretlediği karolarda.
- Şu ifadeyi ele alalım: "the first 500 hold 141 destroyed buildings with the fine-tuned model (draw 0), against 18 zero-shot". Anlamı şu: ilk 500 binada, 0 numaralı çekilişin ince ayarlı modeliyle 141 yıkılmış bina var. Zero-shot modelde bu sayı 18. Bu 500 binanın 433'ü ve 141 yıkılmış binanın 123'ü 43.6 derecelik sahnede. Zero-shot modelin ilk 500 binasının 449'u karlı 44.2 derecelik sahneden geliyor. Bu sahnede 14 yıkılmış bina var. Karlı sahne olmadan zero-shot modelin ilk 500 binasında 51 yıkılmış bina var. İki sahne de olmadan zero-shot modelin ilk 500 binasında 31 yıkılmış bina var. İnce ayarlı modelde bu sayı 52.
- Sahne içi sıralamayı AUC ile ölçüyoruz. AUC'yi yıkılmış ve sağlam binalar arasında hesaplıyoruz. Hasarlı binaları dışarıda bırakıyoruz. En az 10 yıkılmış binası olan altı test sahnesini kullanıyoruz. Aşağıdaki her satır önce zero-shot değerini, sonra ince ayarlı değeri veriyor. Yıkılmış bina sayısıyla ağırlıklandırılmış sahne içi AUC, zero-shot'ta 0.67, ince ayarlıda 0.84.
  - 6.0 derecelik sahnede AUC 0.908'den 0.891'e iniyor.
  - 23.1 derecelik sahnede AUC 0.925'ten 0.845'e iniyor.
  - 27.8 derecelik sahnede AUC 0.934'ten 0.937'ye çıkıyor.
  - 29.2 derecelik sahnede AUC 0.727'den 0.870'e çıkıyor.
  - 43.6 derecelik sahnede AUC 0.596'dan 0.823'e çıkıyor.
  - 44.2 derecelik sahnede AUC 0.708'den 0.919'a çıkıyor.
- Tüm sahneleri birlikte aldığımızda AUC (birleşik AUC, pooled AUC) zero-shot'ta 0.72, ince ayarlıda 0.86. Sahne yaygınlığı bu değere karışıyor. Yaygınlık, bir sahnedeki yıkılmış bina payıdır. Puan olarak yalnızca yaygınlığı kullanınca AUC 0.724 çıkıyor.
- Yaklaşık 28 derecenin altındaki sahnelerde veri, tam ince ayarın sıralamayı iyileştirdiğini göstermiyor. Bu sahnelerde yanlış alarmı yüzde 5'e eşitleyince duyarlılık zero-shot'ta 0.69, ince ayarlıda 0.58.
- Yeniden eğitilmiş bir temel modelle (F8), 43.6 derecelik sahnede ince ayarlı yanlış alarm yüzde 25.6, artı eksi 9.3 puan. Aynı sahnede zero-shot yanlış alarm yüzde 29.1. Yani yıkılmış binaların çoğunu içeren tek sahne, ince ayarın en az işe yaradığı sahne.
- *README'de zaten yazanlar:* README L76, 501 yıkılmış binanın 340'ını içeren sahnenin adını veriyor. Bunu açıyla ilgili bir not olarak veriyor. RQ2 ana sonucuyla ilgili bir not olarak vermiyor. `per_scene.csv`, şekil 9 ve `summary.csv` içindeki açı sütunları zaten mevcut.
- *Maliyet:* düşük, çünkü tablolar hazır.
- *Düzeltme:* sahne bazındaki tabloyu, sahne makro ortalamasını ve açıya göre duyarlılığı README'ye ve model kartına koyun. Sahne makro ortalaması, her sahneye eşit ağırlık veren ortalamadır. Güvenilir karolardaki duyarlılığı ve kapasiteyi bildirin.

### F2. Aralıklar karoları yeniden örnekliyor, test yarısı ise 9 bloktaki 7 sahneden oluşuyor. (Orta öncelik)
- Hizalama kazancı 9.2 puan. Aralığı karo bazında 8.4 ile 9.9, sahne bazında 2.0 ile 12.7. Sahne aralığını, 7⁷ yeniden örneklemin hepsini tek tek sayarak bulduk. Yani olası her yeniden örneklemi hesapladık.
- İnce ayarın yanlış alarmda yarattığı değişimin karo düzeyindeki aralığı −33.3 ile −28.8. Blok düzeyinde değişim yaklaşık −31 puan. Blok düzeyindeki aralık kabaca −48 ile −14.
- İnce ayarlı duyarlılık 0.53. Blok düzeyindeki aralığı yaklaşık 0.14 ile 0.64.
- D4'ün yanlış alarmda yarattığı değişimin karo düzeyindeki aralığı −23.2 ile −19.9. Blok düzeyindeki aralığı yaklaşık −33 ile −9.
- D4'ün duyarlılıkta yarattığı değişimin aralığı −21 ile +0.3 puan. Bu aralık 0'ı içeriyor.
- Yedi sahnelik tam sayım bir hassasiyet aralığıdır. Kalibre edilmiş bir yüzde 95 aralığı değildir.
- *README'de zaten yazanlar:* README L77 şöyle diyor: "the confidence intervals resample tiles, not scenes" (güven aralıkları sahneleri değil, karoları yeniden örnekler). Bu not yalnızca açı maddesinde var. Hizalama, D3 ve D4 aralıkları böyle bir etiket taşımıyor.
- *Maliyet:* düşük.
- *Düzeltme:* her aralığın karo düzeyinde olduğunu belirtin. Blok ya da sahne düzeyinde bir aralık ekleyin.

### F3. Ayrım blok düzeyinde, çekim düzeyinde değil. README L21 de verinin gösterdiğinden fazlasını söylüyor. (Orta öncelik)
- Ayrımda 21 blok var. 9'u test bloğu, 12'si havuz bloğu. Ayrım tek bir tohum kullanıyor.
- Yedi test sahnesinden üçünde havuz karoları da var. Bu sahneler `E222`, `E29F` ve `8327`. Bunlar 580 test karosunun 137'sini içeriyor. Yani karlı sahnedeki iyileşme kısmen aktarım değil, sahne içi uyarlama. 0 numaralı çekilişte oradaki yanlış alarm yüzde 82'den yüzde 5'e iniyor.
- Diğer dört test sahnesi, 501 yıkılmış binanın 466'sını içeriyor. Bu sahneler yalnızca test yarısında. Yani oradaki ince ayarlı sonuçlar gerçek aktarım.
- Çekilişe bağlı olarak 24 ile 31 test karosunun merkezi, ince ayar karolarına 600 m'den yakın. 40 test karosu, aynı sahnedeki bir havuz karosuna bitişik.
- README L21 şöyle diyor: "no test building's neighbourhood was seen" (hiçbir test binasının çevresi görülmedi). 03 numaralı not defterindeki yorumunuz doğru ifadeyi zaten içeriyor: "except at block borders" (blok sınırları dışında). Bu ifadeyi README L21'de kullanın.
- 40 test karosu ve 25 havuz karosu, ayrımın karşı tarafından hizalama kayması da ödünç alıyor. Bu bir hizalama sızıntısı, etiket sızıntısı değil.
- İki yarı birbirinden farklı. Yıkılmış bina yaygınlığı havuzda yüzde 2.3, test yarısında yüzde 1.3. Havuzda 27.8 derecenin altında sahne yok. 27.8 derecede de yalnızca 6 karo var.
- *Maliyet:* ifadeyi düzeltmek ve görülen ile görülmeyen sahnelerin tablosunu eklemek düşük maliyetli. Leave-one-scene-out ise yüksek maliyetli.
- *Düzeltme:* yalnızca test yarısında bulunan dört sahneyi ayrı bildirin. Uzamsal bir tampon ekleyin. Vaktiniz varsa leave-one-scene-out'u ana protokol yapın.

### F4. Hizalama (registration) araması, sonucun bağlı olduğu sahnede sınıra dayanıyor ve doğrulama bu sahneyi kontrol etmiyor. (Orta öncelik, ölçülen etki sınırlı)
- `ncc_shift_search` yaklaşık ±32.5 px'e kadar kaymaya izin verir.
- 1,113 karonun 214'ünde son kaymanın bir bileşeni sınıra 0.5 px'ten yakındır. Bu karolara "sınırda" diyoruz. Bunların 179'u test yarısındadır.
- 43.6 derecelik sahnede 171 karonun 155'i sınırdadır. Bunların 121'i tam olarak dx = −32.5 değerindedir. Bu 121 karonun 110'unda "own" işareti vardır.
- 44.2 derecelik sahnede 168 karonun 48'i sınırdadır. Bunların 22'si sahnenin 66 test karosundandır.
- Beş sahnede 165 "own" tahmini sınırdadır.
- Sınırdaki 179 test karosu, 501 yıkılmış binanın 290'ını içerir. Yani ">35 degrees" (35 derecenin üstü) grubu, aramanın sınıra dayandığı iki sahneden oluşur.
- `configs/default.yaml` dosyasında "observed shifts ~0-20 px" (gözlenen kaymalar yaklaşık 0-20 px) yazar.
- **Ölçülen etki (kiralık bir GPU makinesinde baştan sona yeniden koşu).**
  - Karo paketini açık verilerden yeniden kurduk. Yayımlanan üç ONNX modeli bu pakette yayımlanmış kararları yeniden üretir. ONNX, eğitilmiş modeller için bir dosya biçimidir.
  - Yeniden kurulan paket, 67,856 binanın hepsinde aynı binaları, sınıfı ve alanı verir. Karar uyumu yüzde 99.3 ile 99.5 arasındadır. Test yarısındaki yanlış alarm oranları yayımlanan tablolardan en fazla 0.4 puan farklıdır.
  - Sonra sınırdaki 214 karonun hepsini ±60 px aramayla yeniden hizaladık.
  - Ortak bir merkez kutusunda gradyan NCC, 214 karonun 212'sinde iyileşti. NCC, normalleştirilmiş çapraz korelasyondur. İki görüntünün ne kadar eşleştiğini gösteren bir puandır.
  - Kaymadaki medyan değişim 43.6 derecelik sahnede 9.5 px, 44.2 derecelik sahnede 12.8 px'tir.
  - 7 karo hâlâ yeni sınırın 0.5 px yakınındadır. Bir tahmin sınırın hemen dışında, 62.5 px'tedir.
  - Test yarısında, iki sürümün de tam kapsadığı binaları karşılaştırdık.
  - Daha geniş aramayla D1 zero-shot yanlış alarm oranı yüzde 67.0'dan yüzde 64.5'e düşer. Değişimin karo düzeyindeki aralığı −3.4 ile −1.6 puandır. Duyarlılık 0.772'den 0.759'a iner.
  - D3'te (0 numaralı çekiliş) yanlış alarm yüzde 29.2'den yüzde 27.2'ye düşer. Aralık −2.8 ile −1.3 puandır. Duyarlılık 0.781'den 0.790'a çıkar.
  - D4'te yanlış alarm yüzde 32.2'den yüzde 31.8'e düşer. Aralık −1.5 ile +0.6 puandır ve 0'ı içerir. Duyarlılık 0.621'den 0.629'a çıkar.
  - Karşılaştırılan test karoları şunlardır: 43.6 derecelik sahnede 155, 44.2 derecelik sahnede 22, üçüncü bir sahnede 2. Yani sonuç çoğunlukla 43.6 derecelik sahneyle ilgilidir.
  - Demek ki arama sınırı, o sahnedeki yüzde 67 ve yüzde 29 yanlış alarmın yalnızca yaklaşık 2 puanını açıklar. Ana örüntü bu sınıra bağlı değildir. Açı, sensör ve çözünürlük hâlâ olası açıklamalardır (F5).
  - Her karoda, güvenilirlik denetimini geçip geçmediğine bakmadan karonun kendi geniş tahminini kullandık. Daha yüksek NCC, 43.6 derecede zemin hizalamasının daha iyi olduğunu kanıtlamaz. Bunun nedeni rölyef kayıklığıdır (relief displacement). Rölyef kayıklığı, eğik çekimde çatı gibi yüksek nesnelerin görüntüde kaymasıdır. Aralıklar karo düzeyindedir.
- Güvenilirlik bayrağı tepenin genişliğini ölçer. Tepenin tek olup olmadığını ölçmez. Sentetik bir bina kafesinde (binaların düzenli ızgarası) 40 tahminin 39'u tam bir periyot (bir ızgara adımı) kadar hatalıydı. Ama bayrak bunların hepsini güvenilir saydı. Bu sonuç bizim kendi tahminimizdir. Sizin kodunuzla yeniden üretmedik.
- Kontrol noktaları bu sorunu sınayamaz.
  - 4 karoda 7 nokta vardır. Hiçbiri 31.8 dereceden büyük bir sahnede değildir.
  - Bir karodaki iki nokta arasında 70 px vardır. Dikey kaymaları yaklaşık 15 px farklıdır. Saf bir kayma bunu açıklayamaz.
  - `targets.csv` iki noktayı dışarıda bırakır, çünkü hedef "is on a building roof" (bir bina çatısındadır). Her dışlamanın gerekçesini yazdınız. Lütfen bu iki noktanın dahil olduğu sonucu da bildirin.
  - Bu iki nokta dahil edilince yönteminizin ("ours") medyan hatası 6.2 px, ortalama hatası 10.6'dır. Sahne medyanı kaymasında medyan 7.3, ortalama 9.6'dır.
  - `consensus_check.py`, referans doğru olarak aynı NCC kestiricisini kullanır.
- *README'nin zaten söyledikleri:* README L62 ile 63 kontrol noktası zayıflığını belirtir. "Seven points support the direction of the result, not precise values" (yedi nokta sonucun yönünü destekler, kesin değerleri değil) der. MODEL_CARD L83 ile 84 de bunu belirtir. README şunları henüz söylemiyor: arama sınırındaki kaymalar, ±32.5 sınırı ve 65 ile 72 px arasındaki ilk tur hataları. Bu hatalar commit edilmiş dosyalarda vardır, ama README bunlardan söz etmez.
- *Maliyet:* orta.
- *Düzeltme:* arama sınırındaki tepeleri işaretleyin ve reddedin. Eğik çekim sahnelerinde aramayı genişletin. İkinci tepe denetimi ekleyin. Her ölçütü her `align_source` değeri ve her sahne için ayrı bildirin. Etkilenen sonuçları yeniden hesaplayın. İşin pahalı kısmı, iki operatörle toplanan 50+ bağımsız kontrol noktasıdır.

### F5. "False alarms follow the image angle" (yanlış alarmlar bakış açısını izler): eşleştirilmiş bir test bunu tek sensör içinde destekliyor, ama sensörler ve kentler arasında işe hâlâ başka etkenler karışıyor. (Orta öncelik)
- Tablo, sahne bazında zero-shot yanlış alarm oranını gösterir (sağlamlara göre ağırlıklı, havuz ve test). Tabloda off-nadir bakış açısıdır, native GSD ise özgün çözünürlüktür.

| catalog id | sensor | off-nadir | native GSD | false alarms |
|---|---|---|---|---|
| 1040010082698700 | WV03 | 6.0° | 0.31 m | 2.1% |
| 1040010083278E00 | WV03 | 27.8° | 0.38 m | 3.0% |
| 1050050044DE7E00 | GE01 | 23.1° | 0.48 m | 3.5% |
| 10300100E2226200 | WV02 | 34.0° | 0.66 m | 16.2% |
| 10300100E26DC400 | WV02 | 29.2° | 0.60 m | 20.1% |
| 10300100E18CB600 | WV02 | 34.1° | 0.67 m | 27.9% |
| 10300100E291D100 | WV02 | 31.7° | 0.63 m | 28.4% |
| 10300100E19A4400 | WV02 | 30.8° | 0.62 m | 38.1% |
| 10300500D9F8CC00 | WV02 | 43.6° | 0.89 m | 66.9% |
| 10300100E29F9100 | WV02 | 44.2° | 0.90 m | 86.9% |

- Yanlış alarmı en düşük üç sahne, tam olarak WV02 olmayan üç sahnedir. Üçü de tek bir kenti (İslahiye) kapsar.
- İslahiye içinde açı hiçbir şeyi değiştirmez. Yalnızca test yarısındaki değerler yüzde 2.1, 3.5 ve 2.6'dır.
- README, 25 ile 35 derece için yüzde 18.4 verir. Bu dilim üç değeri birleştirir. Bunlar yüzde 2.6 (WV03), yüzde 14.0 (34 derecede WV02) ve yüzde 20.1'dir (29 derecede WV02).
- Yanlış alarmın açıyla Spearman sıra korelasyonu 0.84'tür. Native GSD ile 0.85'tir. Açı ile native GSD arasındaki korelasyon 0.99'dur (10 sahne).
- `find_maxar_post.py` dosyasının kullandığı Maxar kataloğu, sizin kullandığınız on sahneden fazlasını listeler. Katalogda 8 Şubat tarihli dört WV02 sahnesi daha vardır (39.8 ile 41.7 derece). Bunlar dört kenti kapsar (649 karo).
- Ayrıca 1,113 karonun 774'ünü, 10 gün içindeki iki veya daha fazla sahne tam kapsar. İslahiye'nin 125 karosunun hepsi için böyle üç sahne vardır.
- Aynı karolarda, farklı bir olay sonrası görüntüyle eşleştirilmiş bir test yaptık. Ayrıntılar aşağıdadır.
- Sahne seçimi, 5 km'lik bir hücrenin bulut yüzdesini de kullandı. Bu yüzden 70 İslahiye karosu (64'ü test yarısında) 23.1 derecelik veya 27.8 derecelik sahneyi aldı. Oysa 6.0 derecelik sahne bu karoları tam kapsıyor.
- Model kartı "about 0.3 m resolution" (yaklaşık 0.3 m çözünürlük) der. Bu değer ızgara aralığıdır. Native GSD, 1,113 karonun 988'inde 0.60 ile 0.90 m arasındadır.
- **Eşleştirilmiş sonuç.** Aynı karoları, aynı etiketleri ve yayımlanan modelleri kullandık. Yalnızca olay sonrası sahne değişir. İki sürümü de ±60 px'lik aynı own-shift aramasıyla hizaladık (her karo kendi kayma tahminini kullanır). İki sürüm de karşılaştırdığımız binaları tam kapsar.
  - WV02 içinde, 29 ile 34 derecelik bir sahnenin yerine 40 ile 41.5 derecelik bir sahne koyduk. Bu değişiklik zero-shot yanlış alarm oranını güçlü biçimde artırır.
  - Test yarısı, 179 Osmaniye karosu (12,205 sağlam bina), 29.0 dereceden 40.0 dereceye: zero-shot yanlış alarm yüzde 19.7'den yüzde 64.7'ye çıkar. Değişimin karo düzeyindeki aralığı +42 ile +48 puandır.
  - Test yarısı, 45 karo, 34.0 dereceden 41.5 dereceye: zero-shot yanlış alarm yüzde 9.8'den yüzde 84.8'e çıkar.
  - Havuz karoları (zero-shot, eğitimde hiç görülmemiş) üç durum gösterir. 34.1 dereceden 40.2 dereceye gidince yanlış alarm yüzde 29.2'den yüzde 57.7'ye çıkar. 30.8 dereceden 40.5 dereceye gidince yüzde 39.6'dan yüzde 66.7'ye çıkar. 34.0 dereceden 41.5 dereceye gidince yüzde 14.6'dan yüzde 72.1'e çıkar.
  - 0 numaralı çekilişin ince ayarlı modeli aynı yönü gösterir (179 test karosu: yüzde 0.6'dan yüzde 19.3'e). D4 de bunu gösterir.
  - Neredeyse aynı açıdaki iki sahne, aynı karolarda yine de yaklaşık 10 puan fark edebilir. Bir örnek 30.8 dereceden 31.8 dereceye geçiştir. Orada yanlış alarm yüzde 42.7'den yüzde 32.4'e düşer. Yani tarih, kar ve sahnenin diğer özellikleri de önemlidir.
  - İslahiye sahneleri 6.1, 23.1 ve 28.5 derecedeki WV03 ve GE01 sahneleridir. Bu sahnelerde yanlış alarm, aynı test karolarında yüzde 1.8 ile 6.4 arasında kalır. Değişim aralıklarının çoğu 0'ı içerir.
  - Demek ki eşleştirilmiş sonuç, açı etkisini WV02 içinde yaklaşık 30 ile 41 derece arasında doğrudan gösterir. WV02 olmayan sahnelerde 28.5 dereceye kadar bu etki yoktur.
  - Aynı açıda WV02 ile WV03 ve GE01 karşılaştırmasına hâlâ başka etkenler karışır. Çünkü hiçbir karoda iki sensör ailesinin sahneleri birlikte yoktur. Her kentin sahneleri tek bir aileden gelir. Ayrıca yanlış alarmı düşük sahnelerin hepsi tek bir kenttedir.
  - 40 ile 41 derecedeki alternatif sahneler 8 Şubat tarihlidir. Diğer sahneler 11 ile 13 Şubat tarihlidir. Yani tarih de farklıdır.
  - Duyarlılık da aynı nedenle açıyla artar: model daha fazla "yıkıldı" kararı verir. Bir örnek, Osmaniye test karolarında D1'dir. Orada duyarlılık 0.46'dan 0.83'e çıkar (41 yıkılmış bina).
- **Yeniden eğitilmiş modellerle de tekrarlandı (iki tohumda da).**
  - Osmaniye test karoları, 29.0 dereceden 40.0 dereceye: yanlış alarm yüzde 7.5'ten yüzde 27.8'e çıkar (tohum 42). Tohum 43 ile yüzde 6.1'den yüzde 31.3'e çıkar.
  - Sonraki durum, 45 test karosunda 34.0 dereceden 41.5 dereceye geçiştir. İki tohumda yanlış alarm yüzde 17.1'den yüzde 59.2'ye ve yüzde 4.7'den yüzde 44.4'e çıkar.
  - Havuz karoları, 34.1 dereceden 40.2 dereceye: iki tohumda yanlış alarm yüzde 8.7'den yüzde 33.8'e ve yüzde 12.4'ten yüzde 22.8'e çıkar.
  - Yeniden eğitilmiş modellerde, düşük açılı WV03 ve GE01 sahneleri test karolarında yüzde 1.2 ile 4.9 arasında kalır.
  - Yani WV02 içindeki açı etkisinin yönü tek bir eğitim koşusuna bağlı değildir. Ama etkinin büyüklüğü, yayımlanan modeldekinin yaklaşık yarısıdır (+45'e karşı +20 ve +25 puan).
- Eşleştirilmiş sahne sayılarındaki ve Ek E'deki sahne açıları, katalogdaki sahne değerleridir. Örnekler 43.7, 29.0, 6.1, 28.5 ve 31.8 derecedir. Yukarıdaki tablo medyan karo açısını kullanır. Tablodaki karşılıkları 43.6, 29.2, 6.0, 27.8 ve 31.7 derecedir.
- *README'nin zaten söyledikleri:* README L18 "an association across scenes, not a proven cause" (sahneler arasında bir ilişki, kanıtlanmış bir neden değil) der. README L75 ile 77 ve MODEL_CARD L87 ile 88 aynı şeyi başka sözlerle söyler. Bu satırlar, sensörü ve native GSD'yi açıyla karışan etkenler olarak saymaz. Bölüm başlığı, altındaki metinden daha güçlü bir iddia taşır.
- *Maliyet:* metin ve `scenes.csv` içindeki üç sütun için düşük.
- *Düzeltme:* `scenes.csv` dosyasına platform, native GSD ve azimut ekleyin. Eşleştirilmiş sonucu README'de belirtin. Bu sonuç, WV02 içindeki açı iddianızı güçlendirir. Ayrıca bu verinin eşit açıda sensör etkisini ayıramadığını da yazın.

### F6. Grad-CAM kayma istatistiğine başka etkiler karışıyor ve bu istatistik eğik çekim açıklamasını henüz destekleyemiyor. (Orta öncelik, ikincil iddia)
- Betik her karoda, modelin "yıkıldı" dediği ilk 15 binayı alır. Bunları raster sırasıyla alır (üstten başlayarak satır satır). Bu binalar karonun üst kenarına yakındır.
- Betik, kırpma kenarında kesilen 40 px'lik bir pencerede ölçüm yapar. Kırpma kenarı, 150 pencerenin 87'sini üstten keser.
- Aynı pencerelerde tekdüze bir ısı haritası R = 0.57 verir (yayımlanan değer 0.37). Yalnızca üstten kesilen pencereler 272 derecede R = 0.93 verir (gözlenen 265 derece).
- Kesilmemiş 50 pencerede gerçek Grad-CAM, R = 0.067, p = 0.80 verir.
- Tekdüze ısı haritası bir geometri referansıdır, dikkat için bir sıfır modeli değildir. Bu referans, istatistiğe başka etkilerin karıştığını gösterir. Dikkatin yönsüz olduğunu göstermez.
- Eğik çekim örneği, tek bir sahnenin zero-shot "yıkıldı" kararı en çok olan on karosudur. 149 yanlış alarm ve 1 gerçek yıkım içerir. 6 derecedeki örnekte 17 gerçek yıkım, 20 yanlış alarm ve 1 hasarlı bina vardır.
- Örnekler eşleşsin diye yalnızca yanlış alarmları karşılaştırdık. Eğik çekim sahnesinde ayak izi içindeki dikkat (medyan 0.22), 6 derecedeki örnekten (0.14) fazladır.
- Yöntem, yerel bir hedef için gradyanın ortalamasını tüm harita üzerinden alır. Bu yüzden komşu yıkıntılarda ve yollarda ısı görünür (şekil 16).
- Yöntem uydu azimutunu (uydunun bakış yönünün pusula açısı) kullanmaz. Rayleigh p değerleri, 10 karodaki binaları bağımsız sayar.
- Okurlar bu sonucu kendileri sınayamaz. Çünkü sonuç, yayımlamadığınız iki PyTorch kontrol noktasını (checkpoint) gerektirir. Bu olağan bir tercihtir. Modelleri ONNX dosya biçiminde yayımladınız.
- `.pt` dosyalarını yayımlayın ya da okurların bunlar olmadan hangi denetimleri tekrarlayabileceğini yazın.
- *README'nin zaten söyledikleri:* README L90, "Supporting evidence from one scene per angle, not proof" (açı başına tek sahneden gelen destekleyici kanıt, ispat değil). Bu not örneklem büyüklüğünü kapsar, ama örneklemeyi ve kırpmayı kapsamaz.
- *Maliyet:* geri çekmek veya "keşif amaçlı" diye yeniden etiketlemek için düşük. Yeniden yapmak için orta. Yeniden yapım şunları gerektirir: referans sınıfına göre tabakalı rastgele örneklem, simetrik pencereler, geometrik bir sıfır modeli ve azimut.

### F7. İnce ayar protokolünde doğrulama kümesi yok. Yayımlanan model 0 numaralı çekiliştir ve üç çekiliş içinde yanlış alarmı en yüksek olandır. (Orta öncelik)
- İki mod (dondurulmuş ve tam) ve üç k değeri için test sonuçlarını bildiriyorsunuz. Burada k, ince ayar karolarının sayısıdır. Adım sayısı (400) ve her modun öğrenme oranı not defteri 04'te sabittir. Bir doğrulama kümesi bulamadık.
- k = 200'de dondurulmuş modun yanlış alarmı tam moddan düşüktür (yüzde 6.5, 3.8 ve 4.4). Kesinliği de tam moddan yüksektir. Bu mod şekil 8'de, `summary.csv` dosyasında ve demoda vardır. README metninde yoktur.
- Sınıf ağırlıkları, havuzdaki 533 karonun tamamının piksel sayılarını kullanır. Yani 10 karoluk koşu bile tüm havuzun etiketlerini kullanır.
- 200 karo, çekilişe göre 10,916, 10,221 ve 10,615 bina içerir. Yıkılmış bina sayısı çekilişe göre 355, 265 ve 196'dır. Yani 200 karoda yaklaşık 10,600 etiketli bina vardır. RQ2'ye "200 tiles" (200 karo) yazın.
- 0 numaralı çekiliş, havuzun 333 karosunu kullanmadı. Bunların 121'ini üç çekilişin hiçbiri kullanmadı. Not defteri 06 bu 333 karoyu zaten puanladı.
- 0 numaralı çekilişte bu 333 karoda yanlış alarm yüzde 5.4, duyarlılık 0.71 ve kesinlik 0.17'dir. 200 eğitim karosu yüzde 6.9, 0.77 ve 0.24 verir. Coğrafi test yarısı yüzde 10.2, 0.59 ve 0.069 verir.
- Bu 333 karo doğrulama kümesi olarak kullanılabilir.
- Üç çekiliş birbiriyle örtüşür (ikişer ikişer 72, 65 ve 71 karo, üçünde birden 20 karo). Çekiliş tohumu aynı zamanda eğitim tohumudur.
- Yanlış alarm, çekilişe göre yüzde 10.2, 4.9 ve 5.1'dir. Çekilişler 355, 265 ve 196 yıkılmış bina içerir. k = 10'da bu sayılar 8, 35 ve 1'dir (duyarlılık 0.18, 0.37 ve 0.01).
- Bir çekilişteki yıkılmış bina sayısı, çekilişler arasındaki değişimi açıklamaz. Yeniden eğitilmiş tabanda k = 200 ile 12 çekiliş vardır. Çekilişteki yıkılmış piksel sayısı ile test duyarlılığı arasındaki sıra korelasyonu yalnızca +0.10'dur (rastgele çekilişler). Tabakalı çekilişlerde +0.17'dir. Çekilişler arası değişim yine de büyüktür (F8).
- 0 numaralı çekiliş, üç çekiliş içinde yanlış alarm oranı en yüksek olandır. Onu kalibrasyon, kapasite, inceleme, Grad-CAM, demo ve yayımlanan ONNX dosyası için kullanıyorsunuz. Ama sürüm notları üç çekilişin ortalamasını (yüzde 6.7) verir.
- "fewer than 1 in 10 *destroyed* calls is correct" (her 10 *yıkıldı* kararından 1'den azı doğrudur) metni için kesinlik, çekilişe göre 0.069, 0.109 ve 0.114'tür.
- Bununla ilgili bir nokta kalibrasyon analizindedir. Havuzda belirlenen eşiğin yanlış alarm hedefi, ince ayarlı modelden gelir. Bu hedef, o modelin test yarısındaki yanlış alarm oranıdır (yüzde 10.2). README, en iyi durum satırının test yarısında seçilen bir eşik kullandığını söyler. Havuz satırında böyle bir not yoktur.
- Eşik havuzda seçilince o hedefteki sonuç yüzde 3.3 yanlış alarm ve 0.106 duyarlılıktır. Havuzun max-F1 kesim noktasında sonuç yüzde 10.4 yanlış alarm ve 0.283 duyarlılıktır. İnce ayarlı model yüzde 10.2 ve 0.593 verir.
- *README'nin zaten söyledikleri:* n = 3 (README L41) ve "draw 0" (L66, L81, MODEL_CARD L12).
- *Maliyet:* havuz satırları ve ifade için düşük. Daha fazla çekiliş için orta (GPU).
- *Düzeltme:* kullanılmayan havuz karolarını doğrulama kümesi olarak kullanın. En az 10 çekiliş kullanın ve bunları pozitiflere göre tabakalayın. Çekiliş tohumu ile eğitim tohumunu ayırın. Yayımlanan dosya için 0 numaralı çekilişin sayılarını verin.

### F8. Ana zero-shot sayıları tek bir eğitim koşusundan geliyor. Aynı tarifin kopyaları başka değerler veriyor. Bu, tarifin yayılımını gösterir. Sizin koşunuzda bir hata olduğunu göstermez. (Yüksek öncelik)
- **Kurulum.**
  - D1'i 42'den 46'ya kadar tohumlarla beş kez yeniden eğittik. Aynı xBD yansısında not defteri 02'nin tarifini kullandık.
  - Her yeniden eğitim 6,177 eğitim çifti ve 20 epoch kullanır. AdamW 1e-4, kosinüs çizelgesi, CE + Lovász kaybı ve 512'lik kırpmalar kullanır. Modeli, ayrılmış 200 karoda (hold) seçtik.
  - Birleşik xBD test skoru, 42 ile 46 arasındaki tohumlarda 0.813, 0.815, 0.811, 0.827 ve 0.803'tür. Sizin skorunuz 0.821'dir.
  - Olay bazındaki skorlar sizin örüntünüzü izler (Mexico 0.24 ile 0.25). Yani yeniden eğitim, xBD tarafını aslına sadık biçimde yeniden üretir.
  - İnce ayarı yalnızca tohum 42 ve tohum 43 ile eğitilen iki temel modelde yaptık. İnce ayarda sizin tarifinizi, bilerek yaptığımız üç değişiklikle kullandık.
  - Birincisi, sınıf ağırlıkları yalnızca çekilen 200 karodan gelir. İkincisi, çekilişin ve eğitimin ayrı birer tohumu vardır. Üçüncüsü, veri yükleyici işçilerinin tohumunu kendimiz veririz. Yeni PyTorch sürümleri işçilerde NumPy'a da tohum verir.
- **Türkiye test yarısında zero-shot, yeniden eğitilmiş beş tohum.**
  - Tohum sırasıyla yanlış alarm yüzde 20.3, 21.3, 24.0, 32.9 ve 31.7'dir (ortalama yüzde 26.0). Duyarlılık 0.49, 0.55, 0.65, 0.70 ve 0.72'dir.
  - Sizin tek koşunuz yüzde 37.7 yanlış alarm ve 0.70 duyarlılık verir.
  - Sizin koşularınız tohum 42 kullandı. Bizim tohum 42 kopyalarımız D1 için yüzde 20.3, D4 için yüzde 37.3 verir. Sizin yayımlanan modelleriniz yüzde 37.7 ve 16.2 verir. Yani aynı tohum, başka bir kurulumda aynı sonucu vermez.
  - 43.6 derecelik sahnede beş tohum yüzde 29, 38, 42, 67 ve 62 yanlış alarm verir. Sizin koşunuz yüzde 66.9 verir.
  - Sıralama, çalışma noktasından çok daha az değişir. Yıkılanlara göre ağırlıklı sahne içi AUC 0.709, 0.713, 0.730, 0.666 ve 0.706'dır (ortalama 0.705).
  - Tohum 45'te hem yanlış alarm en yüksek hem AUC en düşüktür. Sizin modelinizde bu AUC 0.668'dir.
  - Yani koşular arası farkın büyük bir bölümü, yerleşik karar kuralının olasılık ölçeğindeki konumundan gelir. Yayılım büyüktür.
  - Yüzde 37.7 değeri (RQ1) ve duyarlılığın 0.70'ten 0.53'e inmesi (RQ2), bu yayılımdaki tek bir noktaya aittir. Bunları birkaç eğitim tohumu üzerinden aralık olarak vermenizi öneririz.
  - Aşağıdaki ince ayar sonuçları, yanlış alarmı daha düşük olan iki temel modeli kullanır (tohum 42 ve 43). Yüzde 32 yanlış alarmlı bir temel modelde göreli düşüş farklı olabilir. Bunu sınamadık.
- **Yeniden eğitilmiş taban üzerinde ince ayar.** Taban, tohum 42 modelidir. Çekilişler sizin havuzunuzdan gelir. Puanlamayı sizin test yarınızda yaptık.
  - 200 karoluk 12 rastgele çekilişte yanlış alarm yüzde 8.5 artı eksi 3.0 puandır (aralık yüzde 3.4 ile 12.6). Duyarlılık 0.53 artı eksi 0.06'dır (aralık 0.40 ile 0.60). Kesinlik 0.08'dir.
  - Yıkım içeriğine göre tabakalı 12 çekilişte yanlış alarm yüzde 10.8 artı eksi 3.3'tür. Duyarlılık 0.58 artı eksi 0.07'dir.
  - Yanlış alarm yaklaşık 2.4 kat azalır. Sizin tek temel modelinizde bu oran 5.6 kattır. Duyarlılık düşmez (0.49'dan 0.53'e).
  - Sahne içi AUC'yi 3 çekilişte hesapladık. Yıkılanlara göre ağırlıklı değer 0.709'dan 0.82'ye çıkar.
  - 43.6 derecelik sahnede AUC 0.651'den 0.79'a çıkar. 29.0 derecelik sahnede 0.775'ten 0.83'e çıkar. 44.2 derecelik karlı sahnede 0.613'ten 0.88'e çıkar.
  - Neredeyse dikey sahnelerde AUC aynı kalır ya da düşer (23.1 derecelik GE01, 0.925'ten 0.86'ya).
  - Yani sıralama kazancı gerçektir. Ama eğik çekim sahneleri ve WV02 sahneleriyle sınırlıdır.
- **İkinci tohumda tekrar.**
  - Tohum 43 temel modeli, zero-shot'ta yüzde 21.3 yanlış alarm ve 0.55 duyarlılık verir.
  - 12 rastgele çekiliş, yüzde 9.2 artı eksi 4.3 yanlış alarm ve 0.59 artı eksi 0.08 duyarlılık verir.
  - 12 tabakalı çekiliş, yüzde 11.9 artı eksi 5.3 yanlış alarm ve 0.62 artı eksi 0.10 duyarlılık verir.
  - 43.6 derecelik sahnede ince ayardan sonra yanlış alarm yüzde 28.4 artı eksi 13.5'tir. Zero-shot'ta bu değer yüzde 38.0'dır.
  - Tohum 43 temel modelinde bir sahneyi dışarıda bırakma (leave-one-scene-out) deneyinde birleşik yanlış alarm yüzde 23.9'dan 7.0'a düşer. Duyarlılık 0.62'den 0.59'a iner.
  - Karlı sahnede yanlış alarm yüzde 78.5'ten 3.2'ye düşer. 43.6 derecelik sahnede yüzde 38.0'dan 30.7'ye düşer. Diğer sahnelerin hepsi iyileşir.
- **Bir sahneyi dışarıda bırakma (leave-one-scene-out).** Tohum 42 temel modelinde 30 koşu yaptık. 10 sahnenin her birini sırayla dışarıda tuttuk. Diğer sahnelerden, 600 m'lik tamponun dışından, 200 karoluk 3 çekiliş kullandık.
  - Dışarıda tutulan her sahneyi yalnızca onu hiç görmemiş modellerle puanladık. Dışarıda tutulan on sahnenin tamamında yanlış alarm yüzde 23.4'ten 6.7'ye düşer. Duyarlılık 0.59'dan 0.57'ye iner.
  - Sonraki satırlar sahne bazında yanlış alarmı verir. Değerler zero-shot'tan ince ayarlı modele doğrudur.
  - 44.2 derecelik karlı sahne yüzde 83.4'ten 2.8'e iner. Bu sahnenin duyarlılığı 0.94'ten 0.48'e iner.
  - 30.8 derecelik sahne yüzde 15.0'dan 3.6'ya iner. 29.0 derecelik sahne yüzde 7.1'den 0.7'ye iner. 34.1 derecelik sahne yüzde 8.5'ten 5.2'ye iner.
  - 43.6 derecelik sahne yüzde 29.1'den 25.8'e iner. Buradaki çekilişler yüzde 15 ile 42 arasında değişir.
  - Neredeyse dikey ya da düşük açılı üç WV03 ve GE01 sahnesinde zero-shot değer yüzde 1.6 ile 2.9'dur. İnce ayardan sonra değer yüzde 1.1 ile 2.0'dır.
  - Yani karlı sahnedeki iyileşme yalnızca sahne içi uyarlamadan gelmez (F3).
  - İki taban kullandık. Bunlar zero-shot yanlış alarmı en düşük olan iki tabandır. İki tabanda da ortalama yanlış alarm, dışarıda tutulan her sahnede düşer.
  - Düşüş WV02 sahnelerinde güçlüdür. Neredeyse dikey WV03 ve GE01 sahnelerinde 1 puanın altındadır.
  - Bazı sahnelerde duyarlılık düşer (karlı sahne 0.94'ten 0.48'e, 29.0 derecelik sahne 0.29'dan 0.17'ye).
  - 43.6 derecelik sahnede güvenilir bir kazanç görünmez. Oradaki bazı tekil çekilişler zero-shot'tan kötüdür.
  - Tohum 42'de bir çekiliş yüzde 42.3 verir, zero-shot ise yüzde 29.1'dir. Tohum 43'te bir çekiliş yüzde 48.2 verir, zero-shot ise yüzde 38.0'dır.
- **Etiket verimliliği.** Bu deney tohum 42 temel modelini, rastgele çekilişleri ve test yarısını kullanır. Burada k, bir çekilişteki karo sayısıdır. Her k için 6 çekiliş yaptık. Yalnızca k = 200 için 12 çekiliş yaptık.
  - Zero-shot yüzde 20.3 yanlış alarm ve 0.49 duyarlılık verir.
  - Aşağıdaki satırlarda yüzde değerleri yanlış alarm oranıdır.
  - k = 10: yüzde 7.0 artı eksi 5.1 ve duyarlılık 0.27 artı eksi 0.20.
  - k = 25: yüzde 7.2 ve duyarlılık 0.33 artı eksi 0.24.
  - k = 50: yüzde 6.2 ve duyarlılık 0.42 artı eksi 0.13.
  - k = 100: yüzde 9.3 ve duyarlılık 0.53 artı eksi 0.10.
  - k = 200 (12 çekiliş): yüzde 8.5 artı eksi 3.0 ve duyarlılık 0.53 artı eksi 0.06.
  - k = 400: yüzde 9.4 artı eksi 5.4 ve duyarlılık 0.53 artı eksi 0.13.
  - Yani birkaç karo bile yanlış alarmı düşürür. Ama yaklaşık 100 karonun altında duyarlılık güvenilir değildir. Yaklaşık 100 ile 200 karodan sonra kazanç yoktur.
  - 43.6 derecelik sahnede yanlış alarm her k için yüzde 16 ile 28 arasında kalır.
- **Dondurulmuş kodlayıcı.** Bu, yalnızca kod çözücüye uygulanan ince ayardır. k = 200 ve 12 çekiliş kullanır.
  - Yanlış alarm yüzde 2.3 artı eksi 1.0'dır. Duyarlılık 0.37 artı eksi 0.07'dir. Kesinlik 0.18'dir.
  - 43.6 derecelik sahne yüzde 5.8 yanlış alarm verir. Tam ince ayar orada yüzde 25.6 verir.
  - Sahne içi AUC, tam ince ayardakiyle aynıdır. Yıkılanlara göre ağırlıklı değer 0.830'dur, tam ince ayarda ise 0.818'dir.
  - Yani iki mod sıralamada değil, çalışma noktasında ayrışır.
  - Not defterleriniz bu modu çalıştırdı. README'deki şekil 8 bunu gösterir. README metni ve model kartı bunu henüz anlatmıyor.
- **Uyarılar.**
  - Sizin kontrol noktanız (checkpoint) ile bizimki küçük ayrıntılarda farklı olabilir. `config.json` ve `history.csv` dosyalarınız ayarlarınızı ve eğitim eğrilerinizi kaydeder. Kitaplık sürümleri ve donanım yine de farklı olabilir.
  - Yeniden eğitilmiş modeller birer yeniden yapımdır, sizin kontrol noktalarınız değildir. Kendi kontrol noktalarınızı Colab'da eğittiniz ve bunlar yayımlanmadı.
  - Yayımlanan ONNX dosyaları (dışa aktarılan modeller) ince ayara izin vermez. Çünkü dışa aktarma, BatchNorm'u evrişimlerin içine gömer.
  - Bu yüzden yeniden eğitimden çıkan sonuçlar tarif için geçerlidir, yayımlanan model için değil.
  - İnce ayar çekilişlerini ve bir sahneyi dışarıda bırakma koşularını tohum 43 temel modelinde tekrarladık. Sonuçlar uyuşuyor (yukarıya bakın). Diğer üç tohumda tekrarlamadık.
  - Beş zero-shot tohumu, eğitim değişkenliği için küçük bir örneklemdir.
  - Sizin yüzde 37.7 değeriniz, gözlenen aralığın (yüzde 20.3 ile 32.9) 4.8 puan üstündedir. Beş tohumun ortalamasının yaklaşık 2 standart sapma (SD) üstündedir.
  - Yani bu değer, tek bir eğitim koşusunun yüksek ama makul bir sonucu gibi görünüyor. Yanlış bir sayı gibi görünmüyor.
  - Test yarısındaki aralıklar çekilişler üzerinden hesaplanmıştır, sahneler üzerinden değil.
  - Yayımlanan ince ayarlı modeli (D3) birebir yeniden üretmedik. D4'ü yeniden eğittik (F10).
- *README'nin zaten söyledikleri:* n = 3 çekiliş (README L41). README şunu henüz söylemiyor: D1'in tohumdan tohuma değişimi.
- *Maliyet:* tek bir RTX 4090 GPU'da her D1 yeniden eğitimi için yaklaşık bir saat.
- *Düzeltme:* D1'i en az 3 tohum üzerinden, aralıklarla bildirin. İnce ayarı zero-shot ile eşleştirilmiş çalışma noktalarında karşılaştırın. README L71 ile 73 bunu D1 ve D4 için zaten yapıyor. Bir sahneyi dışarıda bırakma (leave-one-scene-out) tablosunu verin.

### F9. Karoları eğitim gerektirmeden yeniden örneklemek, zero-shot yanlış alarm fazlasının büyük bölümünü giderir. Bunu çoğunlukla çalışma noktasını kaydırarak yapar. Etiketsiz BatchNorm uyarlaması sıralamaya katkı sağlamaz. (Orta öncelik)
- **Çözünürlük kontrolü.** Yayımlanan modelleri test yarısında, yeniden eğitim olmadan kullandık.
  - Çıkarımdan önce karoları daha kaba bir piksel boyutuna yeniden örnekledik. 0.625 ölçeği yaklaşık 0.5 m verir. 0.5 ölçeği yaklaşık 0.63 m verir. Olasılıkları yeniden 1024 px'e ölçekledik.
  - D1'in zero-shot yanlış alarmı yüzde 37.3'ten 14.2'ye, sonra 8.8'e düşer. Duyarlılık 0.70'ten 0.46'ya, sonra 0.36'ya düşer.
  - Etki WV02 sahneleriyle sınırlıdır. Bu sahnelerin özgün çözünürlüğü 0.6 ile 0.9 m'dir. Karolar bu sahneleri 0.31 ile 0.36 m'lik bir ızgaraya büyütülmüş olarak gösterir.
  - 43.6 derecelik sahne yüzde 66.6'dan 23.8'e, sonra 11.0'a iner. 29.0 derecelik sahne yüzde 19.3'ten 2.4'e iner.
  - WV03 ve GE01 sahneleri çok az değişir. Yanlış alarmları yeniden örneklemeden önce yüzde 2.1 ile 3.5, sonra yüzde 2.2 ile 3.8'dir.
  - Bunun bir kısmı kaymış çalışma noktasıdır. Bir kısmı gerçektir.
  - Bu AUC değerleri, kitte bulunmayan daha eski bir puanlama betiğinden gelir. Kural, 43.6 derecelik sahnede F1'dekinden yaklaşık 0.001 farklı olabilir.
  - 43.6 derecelik sahnede AUC 0.597'den 0.680'e, sonra 0.719'a çıkar. Yüzde 10 yanlış alarmdaki duyarlılık 0.20'den 0.24'e, sonra 0.31'e çıkar.
  - 29.0 derecelik sahnede AUC 0.729'dan 0.795'e çıkar. Yüzde 10 yanlış alarmdaki duyarlılık 0.32'den 0.51'e çıkar.
  - Sizin modelinizde ince ayar, 43.6 derecelik sahnede 0.82 AUC'ye ulaşır. Yani yeniden örnekleme, yayımlanan modelde bu kazancın yaklaşık yarısını geri kazandırır. Üstelik hiç etiket gerektirmez.
  - Yeniden eğitilmiş modellerde daha azını geri kazandırır (aşağıya bakın).
  - D3 ve D4'ü özgün ölçekte eğittiniz. Bu modellerin yeniden örneklemeden sonraki sayıları anlamlı değildir.
- **Aynı yeniden örnekleme, yeniden eğitilmiş modellerde.** Test yarısında iki tohumu da kullandık.
  - Tohum 42 için yanlış alarm yüzde 20.3'ten 8.0'a, sonra 5.6'ya düşer. Duyarlılık 0.49'dan 0.27'ye, sonra 0.21'e düşer.
  - Tohum 43 için yanlış alarm yüzde 21.3'ten 7.0'a, sonra 4.3'e düşer. Duyarlılık 0.55'ten 0.37'ye, sonra 0.29'a düşer.
  - 43.6 derecelik sahnede AUC kazancı, yayımlanan modeldekinden küçüktür. Tohum 42'de AUC 0.651'den 0.689'a, sonra 0.698'e çıkar. Tohum 43'te 0.650'den 0.734'e, sonra 0.745'e çıkar.
  - 29.0 derecelik sahnede AUC yatay kalır. 0.775'ten 0.79'a, sonra 0.755'e gider.
  - Yani yanlış alarmdaki değişimin çoğu çalışma noktasının kaymasıdır.
  - 43.6 derecelik sahnede gerçek bir sıralama kazancı vardır. Oradaki AUC kazancı +0.05 ile +0.10 arasındadır.
  - Bu, ince ayar kazancının (+0.14 ve +0.17) yaklaşık üçte biri ile yarısı kadardır. Diğer sahnelerde gerçek bir sıralama kazancı yoktur.
- **Etiketsiz BatchNorm uyarlaması.** Bu deney, tohum 42 ile yeniden eğitilmiş D1'i kullanır.
  - Tüm BatchNorm istatistiklerini havuz görüntülerinde yeniden hesapladık. Yanlış alarm yüzde 20.3'ten 13.5'e düşer. Ama duyarlılık 0.49'dan 0.21'e düşer.
  - Yıkımla ağırlıklı sahne içi AUC 0.709'dan 0.609'a düşer.
  - Her sahnenin kendi görüntülerinden alınan istatistiklerle yanlış alarm yüzde 18.1, duyarlılık 0.27 ve AUC 0.629 olur.
  - İkinci tohumda aynı uyarlama yanlış alarmı yüzde 21.3'ten 17.0'a indirir. Duyarlılık 0.55'ten 0.43'e düşer. AUC 0.713'ten 0.698'e düşer.
  - Her sahnenin kendi görüntülerinden alınan istatistiklerle ikinci tohum yüzde 21.4 yanlış alarm verir. Duyarlılık 0.42 ve AUC 0.689 olur.
  - Yani bu uyarlama çalışma noktasını kaydırır ve duyarlılığı düşürür. Sıralamayı iyileştirmez. AUC tohum 42'de 0.10, tohum 43'te 0.02 düşer.
  - "Yerel görüntü istatistikleri" tek başına, ince ayarın ne yaptığını açıklamaz.
- *Yorum.* WV02 görüntülerinin özgün çözünürlüğü 0.6 ile 0.9 m'dir. Karolar bu görüntüleri 0.31 ile 0.36 m'lik bir ızgaraya büyütülmüş olarak gösterir.
  - xBD (0.45 ile 0.50 m'de sunulur) ile eğitilmiş bir modele göre bu görüntüler eğitim verisine benzemez.
  - Bu, çözünürlük ve sensör uyumsuzluğu açıklamasıyla uyumludur (F5).
  - Yeniden örnekleme ayrıca ucuz bir ön işleme adımıdır ve etiket gerektirmez. Bunu raporlamanızı öneririz.
- *Maliyet:* düşük (birkaç satır).
- *Düzeltme:* değerlendirmeye bir yeniden örnekleme kontrolü ekleyin. Her sahne için native GSD'yi (özgün çözünürlüğü) belirtin.

### F10. Yeniden eğitilmiş kopyalarımız etiket kuralı sonucunu (D4) yeniden üretmiyor. Yayımladığınız D4'ü yeniden puanlayınca yüzde 15.8 bulduk. (Orta öncelik)
- **Kurulum.** D4'ü 42 ile 45 arasındaki tohumlarla dört kez yeniden eğittik. xBD'deki hafif hasar (minor damage) sınıfını, not defterinizdeki gibi sağlam saydık (`MINOR_TO = 'intact'`). Birleştirilmiş xBD test puanı 0.805 ile 0.813 arasında. Yeniden eğitilmiş D1 kopyaları 0.803 ile 0.827 veriyor.
- **Türkiye test yarısında sıfır atış (zero-shot).** Aşağıdaki her çiftte önce yanlış alarm, sonra duyarlılık (recall) var.
  - Sizin D1 modeliniz yüzde 37.7 ve 0.70 veriyor. D4 modeliniz yüzde 16.2 ve 0.54 veriyor. README bu çifti kanıt olarak kullanıyor. Buna göre etiket kuralı farkın bir kısmını açıklıyor.
  - Yeniden eğitilmiş D1, beş tohumda yüzde 20.3 ile 32.9 arasında yanlış alarm veriyor (ortalama yüzde 26.0). Duyarlılığı 0.49 ile 0.72 arasında.
  - Yeniden eğitilmiş D4, dört tohumda yüzde 37.3, 28.7, 44.1 ve 32.4 yanlış alarm veriyor (ortalama yüzde 35.6). Duyarlılığı 0.75, 0.71, 0.66 ve 0.70.
  - D4 ortalaması D1 ortalamasından 9.6 puan yüksek.
  - Ortalamalar arasındaki farka kesin (exact) permütasyon testi uyguladık. Bir yanda 5, öbür yanda 4 değer var. Test tek yönlü p = 0.04, çift yönlü p = 0.07 veriyor. Dokuz koşunun hepsini birbirinin yerine geçebilir sayıyor.
  - Dört ortak tohum, eşleştirilmiş bir karşılaştırmaya imkân veriyor. D4 eksi D1 farkları +17.0, +7.4, +20.1 ve −0.5 puan. Bu dört farkta işaret çevirme (sign-flip) testi çift yönlü p = 0.25 veriyor.
  - Bu, D4'ün daha yüksek olduğuna dair zayıf bir kanıt. D4'ün daha düşük olduğuna dair ise hiçbir kanıt yok.
  - Yayımladığınız D4'ü yeniden puanlayınca yüzde 15.8 bulduk. Yani sayınız doğrulandı. Yeniden eğittiğimiz dört kopya yüzde 29 ile 44 arasında verdi. Dört koşu, sayınızın yanlış olduğunu gösteremez.
  - 43.6 derecelik sahnede yeniden eğitilmiş D4 yüzde 59 ile 67 arasında yanlış alarm veriyor. Yeniden eğitilmiş D1 yüzde 29 ile 67 arasında veriyor.
- **Sıralama değişmiyor.** Yıkımla ağırlıklı sahne içi AUC, D1 için 0.67 ile 0.73 arasında (ortalama 0.705). D4 için 0.62 ile 0.72 arasında (ortalama 0.685). D4 ortalaması daha yüksek değil.
- **Yorum.**
  - Aynı tarifle zero-shot yanlış alarm oranı yaklaşık yüzde 20 ile 44 arasında oynuyor. Bu oynama, eğitim koşuları ve etiket kuralları arasında görülüyor. Sahne içi sıralama aynı kalıyor.
  - Bu yüzden README'deki tek D1 ve D4 çifti, etiket kuralının bir etkisini gösteremez.
  - Yeniden eğitilmiş dokuz modelde yön tam tersi (p yaklaşık 0.07, çift yönlü).
  - Etiket kuralının bir etkisi varsa, bunu göstermek için her kolda (D1 ve D4) daha fazla tohum gerekir. README L71 ile 73 zaten D1 ve D4'ü aynı yanlış alarm oranında karşılaştırıyor. Bunu daha fazla tohumla tekrarlayın.
- *README şu anda ne diyor:* README, yüzde 16.2'yi etiket kuralının bir sonucu olarak sunuyor (D4 maddesi, yaklaşık L69 ile 73). İki kol için de koşudan koşuya değişimi bildirmiyor.
- *Maliyet:* her kol ve tohum için yaklaşık 80 dakika GPU süresi.
- *Düzeltme:* her kol için üç tohum kullanın. AUC'yi ya da sabit yanlış alarm oranındaki duyarlılığı kullanın. Aksi halde D4'ü tek bir koşu olarak sunun.

## 3. Diğer önemli bulgular

- **Model bina görmediği ya da görüntünün az olduğu yerde zero-shot kararı vermek zorunda kalıyor.**
  - Test binalarının yüzde 46.1'inde, ayak izi içindeki ortalama P(building) 0.5'in altında. P(building), modelin verdiği bina olasılığıdır.
  - Yanlış alarm bu binalarda yüzde 48.1, diğerlerinde yüzde 28.8.
  - Doğru çıkan 351 zero-shot "yıkılmış" kararının 209'u bu binalarda.
  - Test yarısında 1,971 bina, alanının çoğuyla olay sonrası görüntünün dışında kalıyor. Bunların 1,157'si 43.6 derecelik sahnede.
  - Zero-shot, bu binalar arasındaki sağlam binaların yüzde 70.1'ine yıkılmış diyor. Aralarındaki 36 yıkılmış binanın 31'ine de yıkılmış diyor. Orada görüntünün çoğu boş.
  - İnce ayarlı çekilişler bunlardan 9, 11 ve 2 tanesini buluyor.
  - Yalnızca görüntünün kapsadığı binalarda duyarlılık 0.69'dan 0.55'e düşüyor. README L26 ile 30 bunu bildiriyor, ama ana sonuç olarak vermiyor.
  - Piksel puanındaki 0.234'ten 0.376'ya artışın yüzde 56'sı konum belirlemeden (localisation) geliyor. Ayak izleri hazır verildiği için bu kısım hasar tanıma becerisi değil.
  - *Düzeltme:* bir "çekimser" çıktısı ekleyin. Ana sonucu yalnızca görüntünün kapsadığı binalarla verin.
- **Etiketler bu görüntülere bakılarak üretilmedi.**
  - BRIGHT, olay öncesi optik görüntüleri, olay sonrası SAR (radar) görüntülerini ve etiketleri sağlıyor.
  - Hasar noktaları Copernicus EMS, UNOSAT ve FEMA'dan geliyor. Bu kurumlar noktaları görsel yorumla üretmiş.
  - Türkiye için hangi sahnelerin ve tarihlerin kullanıldığı doğrulanmış değil.
  - "Destroyed" (yıkılmış) etiketi "artık yerinde yok" durumunu da kapsıyor. Bu yüzden 13 Şubat'tan sonraki bir yıkım, 7 ile 13 Şubat arası bir görüntüde yıkılmış etiketi taşıyabilir.
  - README "BRIGHT labels light damage" diyor (BRIGHT hafif hasarı etiketler). Biz BRIGHT makalesini farklı okuduk. Kaynağa yeniden bakmadık. Lütfen siz kontrol edin.
  - BRIGHT'ta "damaged" (hasarlı) sınıfı çatlakları ve eksik çatı elemanlarını kapsıyor. Bu, xBD'deki "minor" sınıfıyla aynı.
  - BRIGHT yalnızca "possibly damaged" (muhtemelen hasarlı) kaynak etiketlerini sağlam sınıfına çevirdi.
  - Yani D4 ampirik bir ablasyon. BRIGHT kuralı değil.
  - D4 her kol için tek bir koşu. 25 derecenin altında neredeyse hiçbir şeyi değiştirmiyor. Değer yüzde 2.7'den yüzde 2.2'ye iniyor.
  - Yeniden eğitilmiş çiftler, D4'teki yanlış alarm düşüşünü yeniden üretmiyor (F10).
- **Oracle ayak izleri.**
  - Oracle ayak izleri, modelden değil etiketlerden gelen ayak izleridir.
  - 4 bağlantılı bileşenler sınıfa bakmıyor. Bu yüzden birbirine değen binalar birleşiyor.
  - Karışık sınıflı 440 bileşen var. Eşitlik durumunda sağlam sınıfı kazanıyor.
  - Sağlam bileşenlerin yüzde 19'u 500 metrekareden büyük.
  - Tahmin edilen ayak izleriyle D1'in yıkılmış sınıfı duyarlılığı 0.70 değil, 0.18.
  - Bina bazında (instance) etiketler artık `cvprw26_trainval_instance_labels.zip` içinde mevcut.
- **Hizalama (registration) ablasyonu.**
  - Yumuşatma kontrolü (0.5, 0.5) kaydırması kullanıyor.
  - Bu kontrolün yumuşatma indeksi 0.75. İndeks, hizalamasız durumda 0.55, sahne medyanında 0.50.
  - İki koşu farklı geçerlilik maskeleri kullanıyor. 580 karonun 377'sinde sağlam bina sayısı değişti.
  - README, hizalamanızın sahne başına tek kaydırmaya göre "1.7 points fewer false alarms" verdiğini söylüyor (1.7 puan daha az yanlış alarm). Bu bir üst sınır.
  - README L54 ile 58 karıştırıcı etkeni ve ham koşuyu belirtiyor.
  - Depoya işlenmiş "yalnızca kendi" (own-only) kontrolünde komşu uzlaşısı hiçbir şey katmıyor. Değişim +0.12 puan [-0.02, 0.27].
  - Uygulamadaki "Alignment lowers false alarms" slaytı (hizalama yanlış alarmı düşürür) ham koşuyu gösteriyor.
  - Ham koşuda sahne kaydırması daha iyi: yüzde 34.2'ye karşı yüzde 35.9.
- **xBD referans sonucu (baseline).**
  - 0.821, tüm olayların birleştirilmiş değeri. Tek başına hiçbir olay bu değere ulaşmıyor.
  - Tek bir olayda en yüksek değer 0.703. Medyan hasar F1 değeri 0.32.
  - Meksika'daki 0.0 hasar F1 değeri, 38 çiftteki tek bir yıkılmış binaya dayanıyor.
  - Meksika, kümedeki tek deprem. 121 train, 34 hold ve 38 test çifti var.
  - xBD train, hold ve test kümeleri aynı on olayı içeriyor. Bu yüzden xBD hold bölümünde yapılan model seçimi dağılım içi kalıyor.
  - 0.234 değeri her xBD olayının altında. En düşük olay değeri 0.248. Bu yüzden "at the low end" (alt uçta) ifadesi doğru değil.
  - Yansıdaki (mirror) tier3, 6,369 resmi çiftin 3,378'ini içeriyor. Eksik karolarda bina yok gibi görünüyor.
  - Yani D1, 9,168 resmi eğitim çiftinin 6,177'sini kullanıyor. Model kartı 6,177 çifti veriyor. Resmi kümede 9,168 çift olduğunu söylemiyor.
- **Operasyonel iddialar.**
  - Yüzde 20 inceleme kuralı, elle 7,790 bina incelemek demek. Bu, hemen önceki metinde geçen 500 binalık kapasitenin 15.6 katı.
  - Zero-shot aynı inceleme yüküyle aynı duyarlılığa ulaşıyor: 0.800'e karşı 0.798.
  - "rank areas" (alanları sıralayın) iddiası, hesapladığımızda zayıf çıkıyor.
  - Her karo için tahmin edilen yıkılmış bina sayısını referans sayıyla karşılaştırıyoruz.
  - Spearman sıra korelasyonu ince ayarlı modellerde 0.39 ile 0.43 arasında. Zero-shot için 0.24.
  - Güvenilir karolarda değerler ince ayarlı modeller için 0.20 ile 0.27, zero-shot için -0.04.
  - Kesinlik test karışımına bağlı. Yıkılmış binaların payı sahneye göre yüzde 0.05 ile 2.7 arasında değişiyor.
  - İnce ayarlı çekilişler, 501 yıkılmış binanın 129 ile 171'ine sağlam diyor.
  - "Damaged" (hasarlı) kararlarının kesinliği yüzde 3 ile 5 arasında.
  - Amaçlanan kullanım tanımında açı sınırı yok. Oysa yıkılmış binaların yüzde 71'i 35 derecenin üzerinde.
  - Uygulamada "a usable first screen for field teams" yazıyor (saha ekipleri için kullanışlı bir ilk eleme). Bu metin, alanları sıralama ve binaları etiketlememe tavsiyesiyle pek uyuşmuyor.
- **"Yerel etiketler işe yarıyor" iddiası için kontroller (bu inceleme için koştuk, bkz. F8 ve F9).**
  - İki kontrol denedik. Biri karoları xBD benzeri piksel boyutuna yeniden örnekliyor. Diğeri etiket kullanmayan BatchNorm uyarlaması.
  - Yeniden örnekleme, 43.6 derecelik sahnedeki sahne içi sıralama kazancının üçte biri ile yarısını geri kazanıyor. Etiket gerektirmiyor.
  - Yayımlanan modelde, yeniden eğitilmiş modellere göre daha fazlasını geri kazanıyor.
  - BatchNorm uyarlaması çalışma noktasını kaydırıyor, ama sıralama kalitesini düşürüyor.
  - İnce ayar yine de iki kontrolden daha iyi.

## 4. Yalnızca beş şeyi düzeltecekseniz

1. Sahne bazındaki tabloyu README'ye ve model kartına ekleyin. Sahne makro ortalamasını (sahneler üzerinden ortalama) ve açıya göre duyarlılığı da ekleyin.
   - Her aralığı "karo düzeyinde" diye etiketleyin. Blok ya da sahne bazında bir aralık da ekleyin.
   - *Birkaç saat, hesaplama gerekmez.*
2. Üç iddiayı yeniden ifade edin. Bunlar README L21 ("neighbourhood"), Grad-CAM maddesi ve D4 gerekçesi.
   - Grad-CAM maddesini geri çekin ya da keşif amaçlı olduğunu belirtin.
   - Açı iddiasını koruyun. Ama aynı karo üzerindeki eşleştirilmiş sonucu ve sensör uyarısını ekleyin.
   - *Birkaç saat.*
3. Yalnızca testte yer alan dört sahneyi ayrı bildirin. `scenes.csv` dosyasına platformu ve özgün GSD'yi (özgün çözünürlük) ekleyin.
   - Kullanılmayan havuz karolarını, yapılandırma seçimi için doğrulama kümesi yapın.
   - *Bir gün, yalnızca CPU.*
4. Arama sınırına dayanan kaymaları işaretleyin. İki eğik çekim sahnesi için aramayı genişletin.
   - Ana sonuç sayılarına etkisini ölçtük. Etki, bir sahnede yaklaşık 2 puan yanlış alarm (bkz. F4).
   - Hizalama iddiaları için bu düzeltme yine de gerekli.
   - *Birkaç saatten bir güne kadar, yeniden eğitim gerekmez.*
5. D1'i en az 3 tohumla yeniden eğitin. Zero-shot ve ince ayarlı sayıları aralık olarak bildirin.
   - En az 10 çekiliş yapın. Çekiliş tohumlarını ve eğitim tohumlarını ayrı tutun.
   - Bir sahneyi dışarıda bırakma (leave-one-scene-out) tablosu ve bir yeniden örnekleme kontrolü ekleyin (F8 ile F10 arası).
   - D4 karşılaştırmasını birkaç tohumla verin ya da çıkarın.
   - *GPU, her D1 yeniden eğitim koşusu için yaklaşık bir saat.*

**Bu düzeltmelerden sonra güvenle öne sürebileceğiniz iddialar:**

- xBD'den bu olaya zero-shot aktarım, yerleşik karar kuralıyla zayıf.
  - Yanlış alarm yüzde 16 ile 44 arasında. Duyarlılık 0.5 ile 0.75 arasında. Değerler eğitim koşusuna bağlı.
  - Bu aralıklar, yeniden eğitilmiş dokuz modeli ve yayımlanan modelleri kapsıyor.
  - Zero-shot sahne içi sıralama, neredeyse dikey sahnelerde kabul edilebilir düzeyde. 43.6 derecelik sahnede ise zayıf. Orada AUC 0.58 ile 0.67 arasında.
- 200 yerel karoyla ince ayar, eğik çekim WV02 sahnelerinde sahne içi sıralamayı iyileştiriyor.
  - Bir sahneyi dışarıda bırakma koşularında, hiç görmediği on sahnenin hepsinde ortalama yanlış alarmı da düşürüyor.
  - Bu, kontrol ettiğimiz iki temel modelde de geçerli. Duyarlılık genelde yaklaşık aynı kalıyor.
  - Neredeyse dikey sahnelerde düşüş 1 puanın altında.
  - 43.6 derecelik sahnede düşüş ortalamada yalnızca yüzde 11 ile 19 arasında.
  - Bu sahnede bazı tekil çekilişler zero-shot'tan daha kötü. Yıkılmış binaların çoğu da bu sahnede.
- WV02 içinde yanlış alarm, yaklaşık 30 ile 41 derece arasında bakış açısıyla birlikte güçlü biçimde artıyor. Karolar ve etiketler aynı.
  - 6 ile 28 derece arasındaki WV03 ve GE01 sahnelerinde yanlış alarm düşük.
  - xBD benzeri piksel boyutuna yeniden örnekleme, WV02'deki fazlalığın büyük kısmını gideriyor.
  - Bunu büyük ölçüde duyarlılığı da düşürerek yapıyor. Duyarlılık yaklaşık yarıya iniyor.
  - Aynı açıda sensör etkilerini ayıramıyoruz.
- Karo bazında hizalama, hizalamasız duruma göre açıkça daha iyi. Sahne başına tek kaydırmaya göre kazancı ise küçük.

## Ek A. Alanlara göre küçük bulgular

**Testler ve yeniden üretilebilirlik**
- **Sayı testleri.** Sayı testleri alt dize (substring) eşleştirmesi yapıyor. Böyle bir test, uzun bir metnin içinde yalnızca kısa bir metin arar. Örneğin README'deki ana sonucu "27.7% | 9.9 ± 2.5%" olarak değiştirdik. Testler yine geçiyor. `summary.csv` dosyasını ya da sabitlenmiş SHA değerini değiştirirseniz testler yine geçiyor.
- **Testi olmayan sayılar.** Şu sayıları hiçbir test kapsamıyor: açı tablosu, AUC değerleri, D4, kural tabanlı referans (baseline) ve güven aralıkları (CI). 340/501, kapasite sayıları ve inceleme sayıları da testsiz. 7 test yaklaşık 14 sayıyı kapsıyor. Bu türden testlerin bulunması bile alışılmışın üstünde.
- **Mutantlar.** Mutant, kodun bilerek tek bir hata eklenmiş kopyasıdır. Testler yine geçerse mutant hayatta kalır. 22 demo mutantının 12'si ve 18 hizalama mutantının 14'ü hayatta kalıyor. Şu mutasyonları koştuk: yanlış kayma işareti, en yakın komşu çarpıtması (warp), kaldırılmış kapsama kontrolü ve ters çevrilmiş eşitlik kuralı.
- **API testi.** Bir API testi belirli bir sırada başarısız oluyor. Görmek için `pytest tests/test_demo_api.py::test_geojson tests/test_demo_api.py::test_prediction_and_building` komutunu çalıştırın. İlk test tahmin önbelleğini dolduruyor. Bu yüzden ikinci test önbellekte hazır bir sonuç buluyor. 41 testlik tam takım normal sırada geçiyor.
- **Not defterleri.** Eğitim ve değerlendirme not defterleri Google Colab'da GPU ile çalıştı. Veri ve kontrol noktaları (checkpoint) sizin Drive'ınızda. Altı not defterinin hiçbirinde kayıtlı çıktı yok. Yani not defterleri koşuların günlüğünü taşımıyor. Dört not defteri (02, 04, 05, 06) `QUICK = True` ile geliyor. `config.json` dosyalarınız, D1 ve D4 koşularının `QUICK = False` kullandığını gösteriyor. Düşük maliyetli çözüm: her not defterini Colab'da bir kez baştan sona çalıştırın. Sonra çalıştırılmış kopyaları bir `pip freeze` çıktısıyla birlikte depoya işleyin ya da ekleyin.
- **Değerlendirici.** Not defterleri ve demo, değerlendiricinin birer kopyasını taşıyor. Hiçbir deney `src/quakedmg/metrics.py` dosyasını kullanmıyor.
- **Not defteri 02.** Bu not defteri `RUN` içindeki `MINOR_TO` değerini yok sayıyor. Bir kullanıcı D4 ipucunu izlerse, not defteri D1'i kaldığı yerden sürdürüyor ve D4 etiketleriyle puanlıyor.
- **Betikler.** `make_figures.py`, `review_rules.py` ve `d3_analysis.py`, git'in yok saydığı verileri okuyor. `explain_gradcam.py` ve `export_onnx.py`, herkese açık olmayan `.pt` kontrol noktalarına ihtiyaç duyuyor. README, betiklerin şekilleri yeniden ürettiğini söylüyor. Bu ifade yalnızca sizin için geçerli. Kontrol noktalarını yayımlamamak yaygın bir tercih. README'ye eklenecek bir not durumu netleştirir. D4 için dışa aktarma komutu yok.
- **ONNX eşdeğerliği.** ONNX, eğitilmiş modeller için bir dosya biçimidir. ONNX eşdeğerlik (parity) kontrolü yalnızca rastgele gürültü kullanıyor ve hiçbir doğrulama ifadesi (assertion) içermiyor.
- **Sayı hassasiyeti.** Kaydedilen sonuçlar CUDA fp16 ile üretildi, ama demo fp32 ile çalışıyor. Bunlar iki farklı sayı hassasiyetidir.
- **İndirme.** Zenodo URL'si kavram kimliğini (concept id) kullanıyor ve 404 hatası veriyor. Hugging Face sürümü sabitlenmemiş. İndirme adımında yeniden deneme de yok.
- **Eğitim gereksinimleri.** `requirements-train.txt` dosyası, not defterlerinin sürümleri yazdırdığını söylüyor. Not defterleri yalnızca bir sürümü yazdırıyor.
- **Docker bağımlılıkları.** Docker doğrudan bağımlılıkları sabit sürümlerle kuruyor, ama geçişli paketler değişebilir. Geçişli paketler, doğrudan bağımlılıkların beraberinde getirdiği paketlerdir. Hash yok. İnceleme sırasında starlette 1.11.2 ve pydantic 2.14.4 gördük. Temel imaj digest ile değil, etiketle belirtilmiş.
- **Python sürümü.** `pyproject.toml` Python 3.10 veya üstünü bildiriyor, ama sabitlenmiş sürümler 3.11 gerektiriyor.
- **Matplotlib sürümü.** 16 şeklin 13'ü Matplotlib 3.10.9 izi taşıyor. Sabitlenen sürüm ise 3.11.2.

**Demo ve altyapı**

Bu alanı koda ve yerel çalıştırmalara bakarak değerlendirdik. Docker'a erişimimiz yoktu.

- **Reliable bayrağı.** Olay sonrası görüntüsü olmayan binalar `reliable: true` alıyor. Böyle 561 test binası var. Bunların 558'i sağlam. Zero-shot model bunların 249'una yıkılmış diyor.
- **Model dosya adları.** Demo, model dosya adlarını HTML'de, URL'lerde ve bir başlıkta (header) kaçışlamadan kullanıyor. Yerel bir Chrome testinde, HTML kodu içeren bir model dosya adı betik çalıştırdı. ASCII dışı adlar GeoJSON rotasının 500 döndürmesine yol açıyor. Bu risk yalnızca yerel dosyalar için geçerli.
- **Araç ipucu.** `i18n.js` ve `i18n_pages.js` dosyalarının ikisi de `capTip` tanımlıyor. İkincisi birincisinin yerine geçiyor. Kapasite çerçeveleri açıkken harita araç ipucu "undefined" (tanımsız) gösteriyor. Turun 4. adımı bu çerçeveleri açıyor.
- **Geri basınç.** Sunucuda geri basınç (gelen yüke sınır) yok. Önbellekte olmayan 90 farklı istek `/api/health` yolunu yanıtsız bıraktı. Bu süre, sağlık kontrolünün izin verdiği 5 saniyeyi aştı. 60 özdeş istek 40 model çalıştırmasına yol açtı.
- **İstek kontrolleri.** Sunucu her kökenden (origin) gelen POST isteklerini kabul ediyor. Host kontrolü ve CSP'si (içerik güvenlik politikası) yok.
- **Önbellek.** Önbellek anahtarı model dosyasını hesaba katmıyor. `.json.tmp` çakışmasını, işlemleri zorla iç içe sıralayarak yeniden ürettik.
- **Docker önbelleği ve sağlık kontrolü.** Docker bulguları statik analize ve yazılamayan bir önbellekle yaptığımız yerel teste dayanıyor. Linux'ta daemon `demo/cache` klasörünü root sahipliğinde oluşturuyor. Bu durumda uid 1000 oraya yazamıyor. CI bunu `chmod` ile gizliyor. Önbellek yazılamazken `/api/reference` 500 döndürüyor, ama `/api/health` ok bildiriyor. HEALTHCHECK `ok` alanına bakmıyor.
- **Erişilebilirlik.** Sunum modunda sayfa ok tuşlarını yakalıyor. Bu yüzden kullanıcı bu modda önce/sonra kaydırıcısını klavyeyle kullanamıyor. Odak tuzağı (focus trap) yok. Bina seçme ve üzerine gelme yalnızca işaretçiyle çalışıyor. Bir kontrolün erişilebilir adı yok. "no such tile" (böyle bir karo yok) mesajı hiçbir zaman görünmüyor.
- **OpenAPI.** OpenAPI açıklamasında şema yok.
- **Harita katmanları.** Demo, katmanları UTM karolarının enlem/boylam sınır kutusuna çiziyor. Köşeler 8 m kayıyor.
- **Constructor sayfası.** `#/constructor` boş bir sayfa veriyor.
- **Depoya gömülü (vendored) kütüphaneler.** Bunlar, deponun içinde duran kütüphane kopyalarıdır. `leaflet.js`, özgün (upstream) 1.9.4 sürümüyle eşleşiyor. Bir kontrol, Swagger UI 5.17.14 sürümünün de özgün sürümle eşleştiğini buldu. Depodaki PNG görüntüleri özgün sürümle piksel piksel aynı. Swagger, HTML temizleyen DOMPurify 3.1.4 kütüphanesini içinde taşıyor. Bu sürüm için 25 güvenlik duyurusu var. Uygulama yalnızca kendi API tanımını (spec) görüntülüyor.
- **Arka uç temelleri.** Arka uç temelleri sağlam. Kod dizin atlama (path traversal) açığını kapatıyor ve testler bunu kapsıyor. GeoJSON sırası ve halkaları tam doğru. Girdi doğrulama, root olmayan konteyner, salt okunur bağlamalar ve asgari CI izinleri yerinde. Oylama kodu değerlendirme koduyla birebir aynı.

**Belgeler**
- **Doğru olmayan ya da güncelliğini yitirmiş ifadeler.**
  - README, açı gruplarının her birinde 1 ile 4 arası sahne olduğunu söylüyor. Test yarısında 2, 3 ve 2 sahne var.
  - "37,714 buildings with image cover" (görüntü kapsamı olan 37,714 bina): README'nin kendi tanımı 36,980 veriyor.
  - Uygulama içi metin "±30 pixels" diyor (±30 piksel). `configs/default.yaml` ise "observed shifts ~0-20 px" diyor (gözlenen kaymalar yaklaşık 0-20 piksel). Kaymalar 32.5'e kadar çıkıyor.
  - "120 km²": BRIGHT piksel boyutları yaklaşık 115 veriyor. Bu bizim tahminimiz.
  - Karo sayıları: sayılar birbirinden farklı (1,113 / 1,114 / 1,105).
  - 28 derecenin üstündeki yıkılmış binalar: 420'ye karşı 421. Koddaki eşik 28.3 derece ve altı.
  - `find_maxar_post.py`: bu betik `data/raw/` klasörüne değil, `data/interim/` klasörüne yazıyor.
  - Maxar ve Zenodo bağlantıları: bu bağlantılar yönlendiriyor ya da bir kavram kaydına (concept record) gidiyor. Kayıt artık v2.4 sürümünde.
- **Dayanağı olmayan iddialar.**
  - "every number in the report" (rapordaki her sayı): ortada rapor yok.
  - README'ye göre bina düzeyindeki her sayı, görüntüler ve modeller olmadan CPU'da yeniden hesaplanabilir. Oysa boyut grupları GeoTIFF piksel boyutunu gerektiriyor. Sınırlara dayalı yaklaşık hesap, yüzde 47.3 ve 8.8 yerine yüzde 47.7 ve 8.9 veriyor.
  - "learnt mostly from wind, flood and fire damage" nedensel ifadesi (model çoğunlukla rüzgar, sel ve yangın hasarından öğrendi).
- **Yeniden üretim tablosu.** Tabloda `inspect_bright.py`, `make_pipeline_figure.py`, `make_split.py`, `d4_analysis.py` ve `calibration_analysis.py` yok. Şekil 11 ve 12 de yok.
- **Etiket kodları.** README etiket tablosu 1/2/3 kodlarını kullanıyor, ama CSV dosyaları 0/1/2 kullanıyor. Veri sözlüğü yok.
- **Kararlar ve gerçek binalar.** Karo sınırları ve satır sırası sayesinde okur her kararı gerçek bir binayla eşleyebilir. Buna, çoğu yanlış olan yaklaşık 14,900 zero-shot "yıkılmış" kararı da dahil. Bizce bu konu, "no personal data" (kişisel veri yok) ifadesinin yanında bir cümleyi hak ediyor.

**Şekiller**
- **Şekil 7.** Bu şekil ham koşuyu gösteriyor.
- **Şekil 8.** Bu şekil F1 eksen işaretlerini (0.025 adımlı) 0.03 / 0.08 / 0.12 / 0.18 olarak biçimlendiriyor. Hata çubuklarının etiketi yok.
- **Şekil 9.** Bu şekilde yayılım (spread) yok. İki çubuk aynı etiketi taşıyor: 44 derece.
- **Şekil 12.** Bu şekil iki sayıyı koda gömüyor. Başlığı 38,951 bina diyor, ama grafik 38,330 gösteriyor.
- **Şekil 4.** Sol panelde x etiketleri yok.
- **Şekil 10 ve 14.** Bu şekiller, renk körlüğü simülasyonunda birbirine yakın görünen renk çiftleri kullanıyor.
- **Galeri.** Kar sahnesi (düzeltilmiş) ile eğik çekim sahnesi (düzeltilmemiş) karşıtlığı, görülmüş bir sahneyi görülmemiş bir sahneyle de karşılaştırıyor. Kar satırı, havuz karoları da içeren sahneden geliyor. Düzeltilmemiş olmak azınlıkta kalan sonuç. 0 numaralı çekilişte binaların yüzde 40'ı, 1 ve 2 numaralı çekilişlerde yüzde 20'si böyle. Şekil alt yazısı bir seçim kuralı vermiyor.
- **Hız ölçümü (benchmark).** Hız ölçümü yalnızca `sess.run` süresini kapsıyor. "19 minutes" (19 dakika) ve "about an hour" (yaklaşık bir saat) değerleri yalnızca model süresi. D4'ün mimarisi D1 ile aynı. Aynı oturumda D1'den yüzde 17 daha yavaş.
- **Hizalama iş akışı.** Kaydırmadan sonraki sıfır dolgu, test karosu alanının yüzde 3.0'ını siliyor. 43.6 derecelik sahnede yüzde 5.5'ini siliyor. Neredeyse tüm karolar ikinci bir çift doğrusal (bilinear) geçişten geçiyor.

## Ek B. Daha fazla kontrol gerektiren maddeler

Bu ek, tam olarak kontrol edemediğimiz maddeleri listeliyor. Bunları tahmin ya da şüphe olarak değerlendirin.

- Görüntü, raster ya da kontrol noktası gerektiren maddeler:
  - ±60 aramasının yeniden koşusu. İki ayrı kontrol bunu yeniden üretti. Sonra etkilenen 214 karonun hepsinde sizin fonksiyonlarınızla yeniden koştuk. Bkz. F4.
  - Sentetik kafes (lattice) testi.
  - "own" karolarındaki yüzde 26 ile 29 arası uyuşmazlık.
  - 150 Grad-CAM penceresinden kırpılan 87'si ve R değerleri. Bunları depoya işlediğiniz dosyalardan iki kez yeniden hesapladık. Grad-CAM'i yeniden çalıştırmadık.
  - Yumuşatma indeksleri.
  - Doz modeli. Yöntem için yaklaşık +0.4 veriyor. Hizalamasız durum için 9.2'ye karşı yaklaşık 8.1 veriyor. Bunlar model tahminleri.
  - Karışık sınıflı 440 bileşen.
  - BatchNorm ve paralaks hipotezleri.
- **Paralaks hipotezi:** Paralaks, eğik bakışta yüksek bir nesnenin görünürdeki kaymasıdır. En yüksek açılı iki sahnede ölçülen kayma, kabaca uydunun bakış doğrultusunda.
  - Bir sahne, beklenen 119 dereceye karşı 128 derece veriyor. Ama orada dx sınıra takılıyor (clamped).
  - Diğer sahne, beklenen 281 dereceye karşı 263 derece veriyor.
  - On sahnenin beşinde fark 20 derecenin içinde.
  - En yüksek açılı iki sahnede kayma büyüklükleri 9 ile 13 m yüksekliğe karşılık geliyor.
  - Kestiricinin çatılara kilitlenebildiğini düşünüyoruz. Bu konudaki güvenimiz orta düzeyde.
- Uygulamanın ya da testlerin çalıştırılmasını gerektiren maddeler:
  - XSS, geri basınç, önbellek yarışı ve mutasyon sayıları. XSS, bir web sayfasına betik enjekte edilmesidir.
  - Docker davranışı.
- Son kontrolün yeniden indirmediği dış olgular:
  - BRIGHT içindeki 135,033 bina ve etiket kaynağı.
  - GSD ve bakış açısı (nadirden sapma) için xBD istatistikleri. GSD, bir pikselin yerde kapladığı boyuttur. Nadirden sapma açısı, bakışın düşeyden ne kadar ayrıldığını gösterir.
  - DOMPurify güvenlik duyurusu sayısı. DOMPurify, HTML temizleyen bir kütüphanedir.
  - Türkiye için BRIGHT kıyaslama sonucu (benchmark): mIoU yüzde 48.6 ile 52.7 arasında. mIoU, piksel örtüşmesini ölçen bir puandır.

## Ek C. Dış olgular ve literatür

- xBD yansısı (mirror): 2,799 / 3,378 / 933 / 933 çift (train / tier3 / hold / test).
  - Resmi sayılar 2,799, 6,369, 933 ve 933.
  - Train, hold ve test aynı on olayı içeriyor. Ortak karo adları yok.
  - xBD piksel boyutu 0.45 ile 0.50 m. Özgün çözünürlük 0.31 ile 0.78 m, medyanı 0.64.
  - Olay sonrası bakış açısı (nadirden sapma) 7 ile 44 derece arasında. Karoların yüzde 18'i 35 derecenin üstünde. Harvey olayı 43 ile 44 derece arasında.
  - Yani eğik çekimler xBD aralığının dışında değil.
- Maxar kataloğu (sha256 `2cfb30b8…`) her sahne için platformu ve GSD değerini veriyor. Bunlar F5'teki tabloda. WV02, 1,113 karonun 988'ini kapsıyor.
- Eksik kaynaklar. Her arXiv kimliğinin ve DOI'nin geçerli bir kayda gittiğini kontrol ettik. Her birinin başlık, yazarlar ve yılla eşleştiğini de kontrol ettik.
  - Gupta ve ark. 2019, tam sürüm (1911.09296).
  - Benson ve Ecker 2020 (2011.10328).
  - Gerard ve ark. 2024 (2401.17271).
  - RescueNet, Gupta ve Shah (2004.07312).
  - Weber ve Kané (2004.05525).
  - Xu ve ark. 2019 (1910.06444).
  - Weir ve ark. 2019, eğik bakışta (off-nadir) bina bölütleme (1903.12239).
  - ChangeOS (doi 10.1016/j.rse.2021.112636).
  - Bouchard ve ark. 2022, az etiketle ince ayar (doi 10.3390/rs14112532).
- Literatür kontrolü iki maddeye daha işaret etti. Birincisi, xBD'nin Türkiye-Suriye ve İslahiye'ye aktarımı üzerine 2026 tarihli çalışma. İkincisi, aynı ilçede karın yanlış alarma yol açtığına dair daha eski kanıt.
  - Bu tanımlayıcıları doğrulayamadık. Bu yüzden burada vermiyoruz.
- Projeniz bu literatüre şunları ekliyor:
  - Tüm BRIGHT Türkiye karoları için kendi hizaladığınız optik olay sonrası görüntüler.
  - Her çekim için bina düzeyinde yanlış alarmlar.
  - Coğrafi bölmede bir hizalama ablasyonu ve bir k-shot eğrisi.

## Ek D. Yöntem ve kapsam

Depoyu altı bölüme ayırdık. Her bölüm için kontrol ettiğimiz dosyaların listesini tuttuk. Altı bölüm şunlar:

- Veri toplama ve hizalama (registration). Bu bölümde 12 betik, `registration.py`, üç test dosyası ve kontrol noktası (control point) verisi var.
- Eğitim ve değerlendirme. Bu bölümde 01 ile 06 arası not defterlerinin tüm kod hücreleri ve `src/` var. Bölme ve analiz betikleri de bu bölümde.
- Şekiller ve analiz betikleri. 16 PNG dosyasının hepsine tablolarla karşılaştırarak baktık. Bu bölümde hata galerisi, operasyonel analiz, ONNX dışa aktarımı ve hız ölçümü (benchmark) de var. ONNX, eğitilmiş modeller için bir dosya biçimidir.
- Tüm düz metnin ve uygulama içi sayfaların iddia iddia denetimi. Bu bölüm yaklaşık 210 iddiayı kapsıyor. İngilizce ve Türkçe metinler, QR kodları, bağlantılar ve atıflar da bu bölümde.
- Demo ve altyapı. Bu bölümde tüm JavaScript, CSS, Dockerfile ve iş akışları var. Testleri üç kez çalıştırdık. Ayrıca mutasyon testleri (koda bilerek hata eklenen testler) ve tarayıcıda bir XSS kontrolü (betik enjeksiyonu kontrolü) yaptık.
- Dış olgular ve literatür.

Ayrıca önceki iki geçişten yararlandık. Ayrı bir kaynaktan gelen bir dizi denetim betiğini ve günlüğünü (log) de kullandık. Bu betikleri baştan sona yeniden çalıştırdık ve beş günlüğün hepsini yeniden ürettik. Çalıştırmadan önce betikleri okuduk ve güvenli bulduk.

Son bir kontrol, bu belgenin önceki bir taslağındaki sayıları yeniden hesapladı ve taslağı düzeltti. Ek bir geçiş, README'nin hangi sınırlamaları zaten bildirdiğine baktı. Bu geçiş önem derecelerini ayarladı. README'nin zaten belirttiği maddeleri de işaretledi. Her yeniden hesaplamanın geçici betiklerini sakladık.

**Bağımsız yeniden kurulum.** Ayrı bir koşu, 2 x RTX 4090 GPU'lu kiralık bir makine kullandı. Karo paketini herkese açık BRIGHT ve Maxar kaynaklarından yeniden kurdu. Bunun için `results/split/tiles.csv` içindeki yayımlanmış kaydırmaları yeni indirilmiş, kaydırılmamış kırpıntılara uyguladı.

- Sonra yayımlanan üç ONNX modelini bu paket üzerinde çalıştırdı. CPU kullandı.
- Sonuçları depoya işlenmiş bina bazlı tablolarla karşılaştırdı.
- 67,856 binanın hepsi sınıf ve alan bakımından aynı.
- Karar uyumu D1 için yüzde 99.25, D3 için yüzde 99.42 ve D4 için yüzde 99.46.
- Test yarısındaki yanlış alarm D1 için yüzde 37.30, D3 için yüzde 10.03 ve D4 için yüzde 15.78.
- Yayımlanan değerler yüzde 37.72, yüzde 10.21 ve yüzde 16.15.

Uyuşmazlıklar daha az "yıkılmış" kararı yönünde. Bu, yanlış alarmda yaklaşık 0.2 ile 0.4 puan demek. Olası bir neden, GPU'daki fp16 ile değerlendirmedeki fp32 farkı ya da kütüphane sürümleri. Nedeni kesinleştirmedik.

Betikler ve sonuç tabloları `reproduction/` ve `reproduction/results/results_run1/` içinde.

**Eşleştirilmiş sahne koşusu.** 774 karoda iki ya da daha fazla Maxar sahnesi var. Bu karolarda yayımlanan modelleri hem seçilen sahnede hem de her alternatif sahnede puanladık. Karo, etiketler ve hizalama yöntemi aynı kalıyor. Bunu aynı makinede koştuk.

- Koşu, uygun 774 karonun 766'sından 169,119 bina satırı üretti.
- 45 sahne çifti özeti verdi.
- Dosyalar `reproduction/results/results_run2/` içinde. Betik `phase3_paired_scenes.py`.

İlk denemede çıkarımı CPU'da yaptık. Çok yavaştı. Çıkarımı GPU'lara taşıdık. CUDA 12 için derlenmiş ONNX Runtime'ı conda CUDA kütüphaneleriyle kullandık. Bu, koşuyu yaklaşık 20 kat hızlandırdı. Son karolarda bir ağ okuması takılıp kaldı. Bunu bir HTTP zaman aşımı ve kaldığı yerden devam özelliğiyle çözdük.

**Yeniden eğitim çalışması.** xBD'yi makineye indirdik. Herkese açık yansıdan (mirror) inen veri 24 GB. D1'i beş kez, D4'ü dört kez yeniden eğittik. Her koşu yaklaşık 55 ile 80 dakika sürdü. İki ile dört koşuyu paralel yürüttük.

Ardından şu adımlar geldi:

- Zero-shot puanlama.
- BatchNorm uyarlaması.
- İki temel modelin her birinde 12 rastgele ince ayar çekilişi.
- İki temel modelin her birinde 12 tabakalı ince ayar çekilişi.
- 12 donmuş kodlayıcı çekilişi ve 30 etiket verimliliği çekilişi. Bunlar tohum 42 temel modelini kullanıyor.
- Bir sahneyi dışarıda bırakan 60 koşu. Bu, her temel model için 30 koşu demek.

Her ince ayar ve değerlendirme birlikte yaklaşık 90 saniye sürdü. Bir çözünürlük kontrolü yayımlanan ONNX modellerini kullandı. Daha sonra yeniden eğitilmiş modelleri kullandı.

Betikler `reproduction/train/` içinde. Sonuçlar `reproduction/results/results_run3/` içinde.

Altyapıyla ilgili şu noktaları da not ediyoruz:

- PyPI'nin dosya CDN'i (indirme sunucuları) makineden çok yavaştı. Bu yüzden eğitim ortamını Tsinghua PyPI yansısından kurduk.
- İki D4 kontrol noktasını (checkpoint) makineden kopyalamadık. Kanıt dosyalarını ise kopyaladık.

## Ek E. Yeniden eğitim çalışması: özet tablolar

Bu tablo D1 modellerini gösteriyor.

| D1 modeli | xBD testi (birleştirilmiş, 3 sınıflı piksel puanı) | Türkiye testi: yanlış alarm | duyarlılık | sahne içi AUC (yıkımla ağırlıklı) |
|---|---|---|---|---|
| sizin modeliniz (yayımlanan) | 0.821 | 37.7% | 0.703 | 0.668 |
| yeniden eğitilmiş, tohum 42 | 0.813 | 20.3% | 0.493 | 0.709 |
| yeniden eğitilmiş, tohum 43 | 0.815 | 21.3% | 0.551 | 0.713 |
| yeniden eğitilmiş, tohum 44 | 0.811 | 24.0% | 0.649 | 0.730 |
| yeniden eğitilmiş, tohum 45 | 0.827 | 32.9% | 0.701 | 0.666 |
| yeniden eğitilmiş, tohum 46 | 0.803 | 31.7% | 0.725 | 0.706 |
| tohum 42 + BatchNorm uyarlaması (havuz görüntüleri) | n/a | 13.5% | 0.208 | 0.609 |
| tohum 42 + ince ayar, 12 rastgele çekiliş (200 karo) | n/a | 8.5% ± 3.0 | 0.53 ± 0.06 | yaklaşık 0.82 (3 çekiliş) |
| tohum 42 + ince ayar, 12 tabakalı çekiliş | n/a | 10.8% ± 3.3 | 0.58 ± 0.07 | n/a |

Bu tablo bir sahneyi dışarıda bırakma koşularını gösteriyor. Yeniden eğitilmiş tohum 42 modelini kullandık. Her sahne için 200 karoluk 3 çekiliş yaptık. 600 m tampon bıraktık. Dışarıda bırakılan sahnenin tüm karolarını puanladık.

| dışarıda bırakılan sahne | sensör, açı | zero-shot yanlış alarm / duyarlılık | ince ayarlı yanlış alarm (aralık) / duyarlılık |
|---|---|---|---|
| 1050050044DE7E00 | GE01 23.1 derece | 2.9% / 0.29 | 2.0% (1.6 ile 2.3) / 0.38 |
| 10300100E26DC400 | WV02 29.0 derece | 7.1% / 0.29 | 0.7% (0.5 ile 0.9) / 0.17 |
| 10300100E19A4400 | WV02 30.8 derece | 15.0% / 0.84 | 3.6% (2.0 ile 5.6) / 0.69 |
| 10300100E291D100 | WV02 31.8 derece | 13.9% / 0.88 | 5.6% (3.5 ile 6.9) / 0.96 |
| 10300100E2226200 | WV02 34.0 derece | 13.1% / 1.00 | 2.3% (1.6 ile 3.2) / 1.00 |
| 10300100E18CB600 | WV02 34.1 derece | 8.5% / 0.54 | 5.2% (2.6 ile 7.6) / 0.60 |
| 10300500D9F8CC00 | WV02 43.7 derece | 29.1% / 0.51 | 25.8% (15.1 ile 42.3) / 0.59 |
| 10300100E29F9100 | WV02 44.2 derece | 83.4% / 0.94 | 2.8% (2.5 ile 3.2) / 0.48 |
| 1040010082698700 | WV03 6.1 derece | 1.6% / 0.50 | 1.1% (0.8 ile 1.5) / 0.47 |
| 1040010083278E00 | WV03 28.5 derece | 1.6% / 0.70 | 1.2% (1.0 ile 1.4) / 0.60 |
| on sahnenin tümü, birleştirilmiş | | 23.4% / 0.59 | 6.7% / 0.57 |

Bu tablo D4 modellerini gösteriyor. D4, hafif hasarı sağlam sayıyor. Tüm koşular Türkiye test yarısında zero-shot.

| D4 modeli | xBD testi (birleştirilmiş) | yanlış alarm | duyarlılık | sahne içi AUC (yıkımla ağırlıklı) |
|---|---|---|---|---|
| sizin modeliniz (yayımlanan) | 0.815 | 16.2% | 0.537 | n/a |
| yeniden eğitilmiş, tohum 42 | 0.808 | 37.3% | 0.745 | 0.715 |
| yeniden eğitilmiş, tohum 43 | 0.805 | 28.7% | 0.711 | 0.703 |
| yeniden eğitilmiş, tohum 44 | 0.812 | 44.1% | 0.661 | 0.619 |
| yeniden eğitilmiş, tohum 45 | 0.813 | 32.4% | 0.701 | 0.702 |

Çözünürlük kontrolü, yayımlanan modelleri test yarısında kullandı. D1'in zero-shot yanlış alarmını ve duyarlılığını üç ölçekte gösteriyor.

- 1.0 ölçeğinde yanlış alarm yüzde 37.3, duyarlılık 0.70.
- 0.625 ölçeğinde yanlış alarm yüzde 14.2, duyarlılık 0.46.
- 0.5 ölçeğinde yanlış alarm yüzde 8.8, duyarlılık 0.36.

