# quake-damage-tr kısa incelemesi (main, commit 01e56f8)

Bu metin, yazar için kısa bir özettir. Kanıtlar tam incelemede yer alıyor.

Her madde size üç şey söyler. Ne bulduğumuzu anlatır. Bunun README'de zaten yazıp yazmadığını belirtir. Düzeltmenin maliyetini verir.

## Terimler

- **Yanlış alarm.** Sağlam binalar içinde modelin "yıkıldı" dediklerinin payı.
- **Duyarlılık (recall).** Yıkılmış binalar içinde modelin "yıkıldı" dediklerinin payı.
- **AUC.** Sıralama başarısını ölçen bir puan. 0.5 değeri şans düzeyidir. 1.0 değeri kusursuzdur. AUC'yi tek bir sahnenin içinde hesaplıyoruz. Yıkılmış binaları sağlam binalarla karşılaştırıyoruz.
- **Sıfır atış (zero-shot).** Türkiye'den hiçbir eğitim etiketi görmemiş model.
- **D1, D3 ve D4.** D1 yalnızca xBD ile eğitildi. D3, D1'in 200 Türkiye karosuyla ince ayarlı halidir. D4, xBD'deki hafif hasarı sağlam sayar.
- **Sahne ve karo.** Sahne, tek bir uydu görüntüsü şerididir. Karo, sahneden kesilen bir parçadır. Veride 10 sahne ve 1,113 karo var.
- **Tohum (seed).** Bir eğitim koşusunun rastgele seçimlerini başlatan sayı.
- **R.** Grad-CAM kaymaları için 0 ile 1 arasında bir sayı. 0'a yakın değer, kaymaların ortak bir yönü olmadığını gösterir.

## Güçlü yanlar

Ayrımı kaydetmişsiniz. Biz de birebir yeniden kurabildik.

Bina bazındaki tabloları, modelleri ve özet değerlerini (hash) yayımlamışsınız. Bu sayede çoğu şeyi sizin dosyalarınızdan doğrulayabildik.

Belgelerinizdeki yaklaşık 210 sayıyı commit edilmiş dosyalarınızla karşılaştırdık. Bunların yaklaşık 190'ı tuttu. Bu sayıların listesi bu pull request'te yok.

Karo paketini herkese açık kaynaklardan yeniden kurduk. Yayımladığınız modeller bu pakette neredeyse aynı kararları verdi. Uyum yüzde 99.3 ile 99.5 arasındaydı.

Kendi yönteminizin aleyhine olan sonuçları da bildirmişsiniz. Üç örnek var: ham hizalama koşusu, zayıf kontrol noktaları ve yeniden puanlama farkı.

Kapsam kontrolü ve kural tabanlı referans adil.

## Geliştirilmesi gerekenler, önem sırasıyla

### 1. Duyarlılık sonucu tek bir sahneden geliyor

10300500D9F8CC00 sahnesi yalnızca test yarısında. Görüntü açısı 43.6 derece. Test yarısındaki 501 yıkılmış binanın 340'ı bu sahnede.

Bu sahne olmadan zero-shot duyarlılık 0.70'ten 0.53'e düşüyor. İnce ayarlı duyarlılık 0.53'ten 0.26'ya düşüyor.

Yanlış alarmdaki düşüş bu sahneye bağlı değil.

README L76 sahnenin adını veriyor, ama yalnızca açıyla ilgili bir notta.

Düzeltme: sahne bazında bir tablo ve sahnelerin ortalamasını ekleyin. Bu iş birkaç saat sürer.

### 2. Zero-shot sayıları tek bir eğitim koşusundan geliyor

D1'i sizin tarifinizle beş kez eğittik. xBD test puanı 0.80 ile 0.83 arasında çıktı. Sizin puanınız 0.82.

Türkiye test yarısında yanlış alarm yüzde 20 ile 33 arasındaydı. Duyarlılık 0.49 ile 0.72 arasındaydı.

Sıralama başarısı çok daha az değişti. Sahne içi AUC 0.67 ile 0.73 arasındaydı.

Sizin koşunuz yüzde 37.7 yanlış alarm ve 0.70 duyarlılık verdi. Bu yanlış alarm, bizim en yüksek değerimizin 4.8 puan üstünde. Beş koşumuzun hepsinde yanlış alarm sizinkinden düşüktü. Siz tek bir D1 koşusu yayımlamışsınız. Daha fazla tohum yayılımı gösterir. Bizim modellerimiz sizin tarifinizin kopyalarıdır. Sizin checkpoint dosyalarınız bizde yok. Sizin koşunuz 42 numaralı tohumu kullanmış. Aynı 42 numaralı tohumla eğittiğimiz kopya yüzde 20.3 verdi. Yani aynı tohum, başka bir kurulumda aynı sonucu vermiyor.

README'de bu henüz yazmıyor.

Düzeltme: sonuçları en az üç tohumdan elde ettiğiniz aralıklarla verin. Bir koşu, RTX 4090 GPU'da yaklaşık bir saat sürer.

### 3. İnce ayar işe yarıyor, ama en az 43.6 derecelik sahnede

Her sahneyi sırayla dışarıda tuttuk. Diğer sahnelerden 200 karo ile ince ayar yaptık. Dışarıda tuttuğumuz sahnenin çevresinde 600 m tampon bıraktık.

Dışarıda tutulan on sahneyi birlikte saydığımızda yanlış alarm yüzde 23'ten yüzde 7'ye indi. Sahnelerin ortalaması yüzde 18'den yüzde 5'e indi. Duyarlılık yaklaşık aynı kaldı. İkinci bir temel model de aynı sonucu verdi.

Karlı sahnede (44.2 derece) yanlış alarm yüzde 83'ten yüzde 3'e indi.

43.6 derecelik sahnede yüzde 29'dan yüzde 26'ya indi. Tek tek çekilişler burada yüzde 15 ile 42 arasında değer verdi. Yayımladığınız modellerle (0 numaralı çekiliş) bu sahne yüzde 67'den yüzde 30'a indi. Sizin üç çekilişinizin ortalaması yüzde 20.

Sıralama, eğik çekimli WV02 sahnelerinde iyileşti. 43.6 derecelik sahnede AUC 0.65'ten 0.79'a çıktı. Neredeyse dikey sahnelerde AUC artmadı.

Dondurulmuş bir kodlayıcı (encoder) yüzde 2 yanlış alarm ve 0.37 duyarlılık verdi. AUC değerleri arasındaki fark 0.012. README bu modu bir şekil içinde gösteriyor, ama metinde anmıyor.

### 4. Aralıklar sahneleri değil, karoları sayıyor

Test yarısı, 9 bloktaki 7 sahneden oluşuyor.

Hizalama kazancı 9.2 puan. Karo bazında aralık 8.4 ile 9.9. Sahne bazında aralık 2.0 ile 12.7. Yalnızca yedi sahne olduğu için bu aralık kaba.

README L77 bunu yalnızca açı sonucu için söylüyor.

Düzeltme: aralıkların karo düzeyinde olduğunu belirtin. Blok veya sahne bazında bir aralık ekleyin.

### 5. Ayrım, çekim düzeyinde yapılmamış

Yedi test sahnesinden üçünde havuz karoları da var. Bu sahneler 580 test karosunun 137'sini içeriyor. 40 test karosu bir havuz karosuna bitişik.

README L21, hiçbir test binasının çevresinin görülmediğini söylüyor. Bu ifade, verinin gösterdiğinden biraz daha güçlü.

Düzeltme: cümleyi değiştirin. Yalnızca test yarısında bulunan dört sahneyi ayrı bir tabloda verin.

### 6. Hizalama araması yaklaşık 32.5 pikselde duruyor

Bu durum 214 karoda görülüyor. Bunların 155'i 43.6 derecelik sahnede.

60 piksellik, daha geniş bir arama denedik. Bu arama, o sahnenin etkilenen karolarında yanlış alarmı 0.5 ile 2.7 puan düşürdü. Ana örüntü değişmiyor, ama bu sınırı belirtmelisiniz.

README'de bu henüz yazmıyor.

### 7. Yüksek açılı görüntü daha çok yanlış alarm veriyor, ama başka etkenler de değişiyor

Aynı karoları ve aynı etiketleri kullandık. Olay sonrası görüntüyü değiştirdik. Tarih, çözünürlük ve bakış yönü de farklı.

29 derecelik bir WV02 sahnesi yüzde 20 yanlış alarm verdi. 40 derecelik bir WV02 sahnesi yüzde 65 verdi. Yeniden eğitilmiş bir model yüzde 7.5 ve yüzde 27.8 verdi. Bu modelde artış yaklaşık yarısı kadar.

6 ile 28 derece arasındaki WV03 ve GE01 sahneleri, test karolarında yüzde 2 ile 6 arasında kaldı.

Sensör, özgün çözünürlük ve kasaba birlikte değişiyor. On sahneyle bunları ayıramayız. WV02 görüntülerinin özgün çözünürlüğü 0.6 ile 0.9 m. Karolar 0.31 ile 0.36 m'lik bir ızgara kullanıyor.

Karoları xBD piksel boyutuna yeniden örnekledik. WV02'deki fazla yanlış alarmın çoğu kayboldu. Duyarlılık da 0.70'ten 0.46'ya veya daha aşağıya düştü.

README, L18'de ve L75 ile L77 arasında açı sonucuna "ilişki" diyor. Bu doğru. Ama sensörden ve özgün çözünürlükten söz etmiyor.

### 8. Etiket kuralı sonucu bizim yeniden eğitimimizde tekrarlanmadı

D4'ü dört kez eğittik. Yanlış alarm yüzde 29 ile 44 arasındaydı. Ortalama yüzde 36 oldu.

Beş D1 koşusu yüzde 20 ile 33 arasında değer verdi. Ortalama yüzde 26 oldu. Dokuz koşunun hepsini karıştırdığımızda fark için p yaklaşık 0.07 çıkıyor. Ortak dört tohumu eşleştirdiğimizde p 0.25 çıkıyor. Yani kanıt zayıf.

Yayımladığınız D4, bizim yeniden puanlamamızda yüzde 15.8 verdi. Yani bu sayı doğrulandı. Bizim dört kopyamız yüzde 29 ile 44 arasında değer verdi. Sizin 42 numaralı tohumunuz yüzde 16.2 verdi. Aynı 42 numaralı tohumla eğittiğimiz kopya yüzde 37.3 verdi. Dört koşu, sizin sayınızın yanlış olduğunu gösteremez.

README her kol için tek bir koşu gösteriyor.

Düzeltme: her kol için birkaç tohum kullanın ya da sonucun tek koşuya dayandığını yazın.

### 9. Grad-CAM yön iddiası iki etkiyi karıştırıyor

Kod, her karoda modelin "yıkıldı" dediği ilk 15 binayı raster sırasıyla alıyor. Pencereleri kırpma sınırında kesiyor.

Kesilmemiş 50 pencere bulduk. Bu pencerelerde R 0.07. Tüm pencerelerde ise 0.37.

README L90 "not proof" (kanıt değil) diyor. Ama bu nedeni belirtmiyor.

Düzeltme: iddiayı kaldırın ya da rastgele örneklerle yeniden deneyin.

### 10. Hızlı düzeltmeler

- Birkaç eski sayıyı ve dosya yolunu düzeltin.
- Sayıları sınayan testleri güçlendirin.
- İnce ayar seçimleri için bir doğrulama kümesi ekleyin. Her çekiliş yaklaşık 333 havuz karosunu kullanmıyor. Bu karolar doğrulama kümesi olabilir. Üç çekilişinizin hiçbirine girmeyen karo sayısı yalnızca 121.

## Beş şey düzeltecekseniz

Tam incelemede daha uzun bir liste var.

1. README'ye ve model kartına sahne bazında bir tablo ve bir ortalama ekleyin. Bu iş saatler sürer.
2. Zero-shot ve ince ayarlı sayıları, en az üç tohumdan elde ettiğiniz aralıklarla verin. Bu iş GPU'da saatler sürer.
3. Üç iddiayı değiştirin: README L21, Grad-CAM metni ve D4 metni. Bu iş saatler sürer.
4. Aralıkların karo düzeyinde olduğunu belirtin. Blok veya sahne bazında bir aralık ekleyin. Bu iş saatler sürer.
5. Arama sınırına takılan kaymaları işaretleyin. Eğik çekimli sahnelerde aramayı genişletin. Bu iş saatler ile bir gün arasında sürer.

## Bu düzeltmelerden sonra da geçerli kalan sonuçlar

xBD'den bu olaya zero-shot aktarım, yerleşik karar kuralıyla çok sayıda yanlış alarm veriyor.

200 yerel karo ile ince ayar, dışarıda tutulan on sahnenin hepsinde ortalama yanlış alarmı düşürüyor. Bu, iki temel modelde de geçerli. Duyarlılık genel olarak yaklaşık aynı kalıyor. 43.6 derecelik sahnede göreli düşüş yalnızca yüzde 11 ile 19. Bu, 3 ile 7 puan eder. Bu sahnede tek bir çekiliş zero-shot'tan kötü çıkabilir.

WV02 içinde bakış açısı yaklaşık 30 dereceden 41 dereceye çıkınca yanlış alarm güçlü biçimde artıyor. Bu sahneler arasında tarih ve özgün çözünürlük de farklı.

Karo bazında hizalama, hiç hizalamamaktan iyi. Sahne başına tek kaymaya göre kazancı ise küçük.

## İncelemeyi nasıl yaptık, sınırları neler

Depoyu altı parçaya böldük ve her parçayı kontrol ettik. Bazı parçaları kiralık bir GPU makinesinde de çalıştırdık. Karo paketini herkese açık verilerden yeniden kurduk. Yayımlanan modelleri yeniden puanladık. D1'i beş kez, D4'ü dört kez eğittik. İki temel modelin her birinde 24 ince ayar çekilişi yaptık. Her seferinde bir sahneyi dışarıda bırakan testler yaptık. Ayrıca bir çözünürlük testi ve aynı karonun iki görüntüsüyle bir test yaptık.

Yeniden eğitilmiş modeller sizin tarifinizin kopyalarıdır. Sizin checkpoint dosyalarınız değildir.

Not defterlerinizi çalıştırmadık. Bu defterler Colab'da çalışmış ve kayıtlı çıktıları yok.

Docker'ı çalıştırmadık.

Beş temel modelden ikisinde ince ayar yaptık. AUC değerleri, xBD puanları, yeniden örnekleme sonuçları ve Grad-CAM kontrolü için başka dosyalar gerekiyor. Bu dosyalar bu pull request'te yok.
