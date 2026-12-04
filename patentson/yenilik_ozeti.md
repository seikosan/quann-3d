# v1 ve v2 Neleri Yenilik Olarak Sunuyor? (Teknik Dilden Özet)

## v1 — "Bulutun şekli cevaptır"

**Çalışma şekli:**
Girdi (bir cümle ya da veri kaydı) önce sayılara çevrilir; her kelime/alan
geometrik uzayda bir **nokta** olur. Girdi böylece bir "nokta bulutu"na
dönüşür. Model kelimelerin sırasına bakmaz; noktalar **arasındaki
mesafe ve açılara** — yani bulutun **şekline** — bakar ve cevabı (sonraki
kelime ya da sınıf) bu şekilden üretir.

**Yenilikleri:**

1. **Sıradan bağımsız temsil:** Cevap bulutun şeklinden geldiği için,
   kelimelerin hangi sırayla listelendiğinden bağımsızdır.
2. **Açıklama aynı modelden çıkar:** Ayrı bir "açıklama modeli" yoktur.
   "Bu kelime cevaba ne kadar katkı verdi?" diye sormak için o nokta
   buluttan gerçekten **kaldırılır** ve model yeniden çalıştırılır;
   cevabın ne kadar değişmesi, kelimenin katkısıdır.
3. **Bölgelere isim verme:** Benzer kayıtlar geometrik uzayda aynı
   "bölgelerde" toplanır. Bu bölgeler, içinde sık geçen kelimelerden
   okunabilir isimler alır (ör. "hesap, faiz, bakiye" sık geçen bir bölge).
4. **İki grubun karşılaştırılması:** İki grup kaydı (ör. önce/sonra) aynı
   bölgelere yerleştirilir ve bölge dağılımlarının nasıl kaydı ölçülür.

## v2 — "Bulut hareket eder, nerede durursa cevap odur"

**Çalışma şekli:**
Girdi yine bir nokta bulutuna çevrilir; ama bu bulut **statik değildir**.
Öğrenilmiş "evrim" işlemleriyle adım adım (T adım) dönüştürülür — bir
topun yüzeyde yuvarlanıp bir vadiye oturması gibi düşünülebilir. Sonda
bulut, önceden öğrenilmiş **attractor** (çekim noktası) noktalarından
birinin yakınına oturur. **Hangi attractor'a yakınsa cevap odur.**

**Yenilikleri:**

1. **Karar "oturmak"la alınır:** Cevap ayrı bir çıktı katmanı hesabıyla
   değil, bulutun nerede oturduğunun kendisiyle belirlenir.
2. **Güven skoru geometrik:** Bulut sıkı toplanmış ve attractor'a yakınsa
   güven yüksek; dağınıksa ve uzaktaysa güven düşüktür.
3. **OOD (dağılım dışı) tespiti bedava:** Bulut oturmazsa — dağılır ya da
   tüm attractor'lardan uzak kalırsa — model "bu tür girdiyi tanımıyorum"
   der. Bunun için ek model ya da parametre gerekmez.
4. **Açıklama = trajektör:** Açıklama, bulutun T adım boyunca izlediği
   yoldur; v1'deki "bu kelimeyi kaldırırsak ne değişir?" sorgusu da
   aynen vardır.
5. **Daha küçük dil modeli çıktısı:** Dil modeli versiyonunda attractor
   deposu hiyerarşiktir (önce grup, sonra kelime); çıktı katmanı
   geleneksel mimarilere göre belirgin şekilde küçülür.

## Neden iki ayrı icat?

v1'deki bulut **statiktir**; v2'deki bulut **hareket eder ve oturur**.
v2'nin claim'leri evrim + attractor gerektirir, v1'de bunlar yoktur
(v1 metninde attractor/evolution gibi kelimeler hiç geçmez). Bu yüzden
iki ayrı başvuru olarak sunmayı düşünüyoruz.
