# دسته‌بندی گزارش‌های حوادث دریایی با استفاده از مدل‌های زبانی

**Classification of Marine Incident Reports Using Language Models**

پایان‌نامه‌ی کارشناسی ارشد، دانشگاه صنعتی شاهرود.
دانشجو: محمد مهدی عرب · استاد راهنما: دکتر هدی مشایخی · استاد مشاور: دکتر مریم خدابخش

## دسترسی سریع

| برای چه کاری؟ | فایل‌ها |
|---|---|
| جلسه با استاد راهنما | [گزارش استاد](presentations/Thesis-Meeting/01-supervisor-report.pdf) · [پاورپوینت ارائه](presentations/Thesis-Meeting/03-thesis-presentation-fa.pptx) · [راهنمای شخصی دانشجو](presentations/Thesis-Meeting/02-personal-study-guide.pdf) |
| آزمایش پایانی پیش‌آموزش و دسته‌بندی | [مقایسهٔ نهایی سه بذر](AI-Paper-main/maib-bert-pretraining-server/reports/comparison.md) · [کد دسته‌بندی ۹‌کلاسه](AI-Paper-main/maib-bert-pretraining-server/step4_finetune.py) · [پیش‌بینی‌های آزمون](AI-Paper-main/maib-bert-pretraining-server/results) |
| مطالعهٔ اول دربارهٔ معماری و عدم توازن رده‌ها | [کد و دستور اجرا](maib-thesis/README.md) · [جدول نتایج](maib-thesis/reports/main_table.md) |
| مقالهٔ اول | [متن مقاله (PDF)](docs/Imbalanced%20Maritime%20Incident%20Classification%20Using%20BERT%E2%80%93BiLSTM%20with%20Attention%20and%20LLM-Based%20Data%20Augmentation/main.pdf) · [نسخهٔ Word](docs/Imbalanced%20Maritime%20Incident%20Classification%20Using%20BERT%E2%80%93BiLSTM%20with%20Attention%20and%20LLM-Based%20Data%20Augmentation/main.docx) · [منبع LaTeX](docs/Imbalanced%20Maritime%20Incident%20Classification%20Using%20BERT%E2%80%93BiLSTM%20with%20Attention%20and%20LLM-Based%20Data%20Augmentation/main.tex) |
| طرح پایان‌نامه | [پروپوزال](docs/proposal/Proposal.pdf) · [مدارک ثبت ایرانداک](docs/proposal/registration) |
| منابع و ارائه‌های پیشین | [مقالات مرجع](docs/papers) · [راهنمای فارسی مقاله](docs/paper_guide_fa.pdf) · [ارائه‌ها](presentations) · [قالب کنفرانس IEEE](docs/templates/IEEE-conference-template-062824) |

## نسخه‌های پیش‌آموزش

- [نسخهٔ لپ‌تاپ](maib-bert-pretraining) شامل کد پیش‌آموزش و [نتایج اجرای مقدماتی](maib-bert-pretraining/archive/light/reports/comparison.md) است.
- [نسخهٔ سرور](maib-bert-pretraining-server) راهنمای اجرا و نوت‌بوک‌های سرور را دارد. [بستهٔ آمادهٔ انتقال](maib-server.zip) شامل داده‌ها و فایل‌های لازم برای اجراست.
- [پوشهٔ اجرای نهایی](AI-Paper-main/maib-bert-pretraining-server) شامل گزارش‌های پیش‌آموزش و نتایج ریزتنظیم است. در این آزمایش، BERT ساده با پیش‌آموزش روی متن‌های بخش آموزش به میانگین Macro-F1 برابر ۰٫۹۱۶ و دقت ۹۳٫۹٪ رسید.

## نتایج مطالعهٔ اول

دادگان عمومی MAIB، ۹ کلاس، ۸۶۵ گزارش آزمون. میانگین ± انحراف معیار روی ۲ seed.

| پیکربندی | Macro-F1 | Recall کلاس‌های بحرانی | Accuracy |
|---|---:|---:|---:|
| TF-IDF + SVM | 0.885 | 0.827 | 0.914 |
| TF-IDF + SVM + oversampling | 0.885 | 0.834 | 0.917 |
| TF-IDF + SVM + افزایش داده با مدل زبانی | 0.889 | 0.850 | 0.916 |
| BERT | 0.898 ± 0.007 | **0.873 ± 0.008** | 0.927 |
| BERT + BiLSTM (مقاله‌ی مرجع) | 0.901 ± 0.004 | 0.851 ± 0.040 | 0.928 |
| BERT + BiLSTM + Attention | 0.905 ± 0.004 | 0.845 ± 0.016 | 0.931 |
| + Attention + wce | 0.914 ± 0.006 | 0.868 ± 0.016 | **0.935** |
| + Attention + focal | 0.905 ± 0.001 | 0.858 ± 0.012 | 0.930 |
| + Attention + cb | 0.910 ± 0.001 | 0.857 ± 0.000 | **0.935** |
| + Attention + oversampling | 0.909 ± 0.001 | 0.851 ± 0.008 | 0.931 |
| + Attention + افزایش داده | 0.908 ± 0.009 | 0.862 ± 0.008 | 0.932 |
| **+ Attention + wce + افزایش داده (بهترین)** | **0.915 ± 0.002** | 0.868 ± 0.016 | **0.935** |
| + Attention + wce، BiLSTM ۳۸۴×۱ | 0.909 ± 0.003 | 0.862 ± 0.007 | 0.929 |
| + Attention + wce، BiLSTM ۱۲۸×۲ | 0.910 ± 0.007 | **0.873 ± 0.008** | **0.935** |
| + Attention + wce، BiLSTM ۳۸۴×۲ | 0.913 ± 0.001 | 0.868 ± 0.016 | 0.932 |

- همه‌ی مدل‌های BERT از خط مبنای کلاسیک بهترند.
- BiLSTM و attention با تنظیمات یکسان بهبودی بیشتر از نوسان بین seedها ندادند (RQ1)؛ BiLSTM بزرگ‌تر (۳۸۴ واحد یا ۲ لایه) هم کمکی نکرد.
- تابع زیان وزن‌دار (`wce`) بیشترین بهبود را داد (RQ2). بهترین Macro-F1 (0.915) از wce همراه با افزایش داده است؛ برتری‌اش بر wce تنها (0.001) در حد نوسان است. عدد پررنگ: بیشترین مقدار هر ستون.
- oversampling روی هیچ‌کدام از دو مدل بهبود روشنی نداد.
- افزایش داده با مدل زبانی (بازنویسی گزارش‌های کمیاب) SVM را کمی بهتر کرد، ولی روی BERT بهبودی بیشتر از نوسان بین seedها نداد ([گزارش کامل](presentations/1405-7-21_full-report/report_fa.md)).

جزئیات کامل در [`maib-thesis/reports/main_table.md`](maib-thesis/reports/main_table.md) و گزارش Word در `presentations/` است.

## اجرا

```bash
cd maib-thesis
pip install -r requirements.txt
python step1_prepare_data.py
```

دستورهای کامل و توضیح هر فایل در [`maib-thesis/README.md`](maib-thesis/README.md) آمده است.
