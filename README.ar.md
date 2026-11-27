# تقسيم عملاء ومبيعات BigMart

[English](README.md) | **العربية**

تقسيم غير موجّه (Unsupervised) لـ 8,523 سجل مبيعات من بيانات BigMart باستخدام PCA وK-Means وDBSCAN. النتيجة 5 شرائح لها معنى تجاري واضح، فوق خط تنظيف بيانات من غير ما نمسح ولا صف.

![ملف الشرائح](results/segment_profiles.png)

## أهم النتائج

| الشريحة | نسبة الصفوف | متوسط المبيعات | نسبة الإيراد |
|---|---|---|---|
| المنتجات الغذائية الأساسية (سوبرماركت Type 1) | 44.4% | 2,321 | 47.3% |
| الفروع الرئيسية (Type 3) | 17.8% | 3,025 | 24.6% |
| المنزلية وغير الغذائية (Type 1) | 16.4% | 2,405 | 18.1% |
| الفروع الأحدث (Type 2) | 8.9% | 2,000 | 8.1% |
| منتجات محلات البقالة | 12.6% | 333 | 1.9% |

- نوع الفرع بيأثر على المبيعات أكتر بكتير من السعر. متوسط السعر حوالي 140 في كل الشرائح.
- فروع Type 3 بتحقق حوالي 39% زيادة عن المتوسط العام للصف الواحد (3,025 مقابل 2,181).
- محلات البقالة 12.6% من الصفوف لكن 1.9% بس من الإيراد.

| النموذج | عدد الشرائح | Silhouette | Davies-Bouldin | Calinski-Harabasz |
|---|---|---|---|---|
| K-Means (k = 5) | 5 | 0.280 | 1.46 | 1,703 |
| DBSCAN (eps 3.0, min_samples 36) | 15 | 0.330 | 1.15 | 1,108 |

DBSCAN درجته أعلى، لكنه بيقسم البيانات (أغلبها فئات) لـ 15 مجموعة صغيرة. استخدمنا K-Means للشرائح النهائية لأن نتايجه أسهل في اتخاذ القرار. الدرجات محسوبة من غير نقاط الـ noise.

## المنهجية

1. **الفحص:** 1,463 وزن ناقص، و2,410 حجم فرع ناقص، و526 قيمة Visibility صفر (مستحيلة)، وتسميتين لنوع الدهون مكتوبين بـ 5 أشكال.
2. **التنظيف من غير حذف صفوف:** الوزن بيتعبّى من نفس المنتج في فروع تانية، وحجم الفرع من نوع الفرع، والـ Visibility الصفر بيتعامل كقيمة ناقصة. الالتواء بيتعالج بـ log بدل حذف القيم الشاذة.
3. **الخصائص:** عمر الفرع، حجم الفرع ومستوى الموقع كترتيب حقيقي، مؤشر الكميات المباعة، وOne-hot لنوع الفرع وفئة المنتج ونوع الدهون. كله بعد Standardization.
4. **اختيار k** بالـ Elbow والـ Silhouette (من 2 لـ 10).
5. **التجميع والتقييم** بـ K-Means وDBSCAN (منحنى k-distance لاختيار eps)، وبعدين ملف كل شريحة.

التفاصيل في [docs/methodology.md](docs/methodology.md).

![اختيار k](results/choosing_k.png)

## التشغيل السريع

```bash
git clone https://github.com/Ibrahim-Al-Jid/bigmart-customer-segmentation.git
cd bigmart-customer-segmentation
pip install -r requirements.txt

python src/segmentation.py            # بيطبع المقاييس وملفات الشرائح
cd src && python make_figures.py      # بيعيد بناء الرسومات في results/
jupyter notebook notebooks/01_bigmart_segmentation.ipynb
```

## هيكل المشروع

```
.
├── data/bigmart_sales.csv              البيانات الخام (8,523 صف)
├── notebooks/01_bigmart_segmentation.ipynb   التحليل الكامل بالنتائج
├── src/
│   ├── segmentation.py                 التنظيف والخصائص والتجميع والمقاييس
│   └── make_figures.py                 رسومات الـ README
├── results/                            الرسومات وملف segment_profiles.csv
├── docs/methodology.md
├── requirements.txt
└── LICENSE
```

## الحدود والخطوات الجاية

- Silhouette حوالي 0.28 يعني الشرائح متداخلة شوية مش منفصلة بحدة.
- مكونين PCA بيحتفظوا بـ 32% بس من التباين، فالرسم ثنائي الأبعاد تقريبي.
- البيانات لسنة واحدة (2013)، فمينفعش نحلل اتجاهات عبر الزمن.
- الجاي: Gaussian Mixture، Hierarchical Clustering، ترميز Item_Type، واختبار ثبات النتايج مع seeds مختلفة.

## التقنيات

Python, pandas, NumPy, scikit-learn, Matplotlib, Seaborn, Jupyter.

## الترخيص

MIT، شوف [LICENSE](LICENSE).
