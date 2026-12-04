# SignMate VSL — FastAPI demo

MVP thử nghiệm cho ba luồng: **Text → video ký hiệu**, **Speech → video ký hiệu** và **video ký hiệu → Text**. Hệ thống dùng FastAPI làm API, CSV làm từ điển nhãn, video MP4 làm dữ liệu phát lại; mô hình AI chỉ tham gia ở một số bước và được nạp khi cần.

## Mục lục

- [Tổng quan kiến trúc](#tổng-quan-kiến-trúc)
- [Luồng Text → video](#luồng-text--video-vsl)
- [Luồng Speech → video](#luồng-speech--video-vsl)
- [Luồng video → Text](#luồng-video-vsl--text)
- [Cài đặt](#cài-đặt)
- [Dataset video](#dataset-video)
- [Cấu hình Ollama Cloud](#cấu-hình-ollama-cloud-tùy-chọn)
- [Chạy ứng dụng](#chạy-ứng-dụng)
- [API và cách thử](#api-và-cách-thử)
- [Cấu trúc thư mục](#cấu-trúc-thư-mục)
- [Giới hạn hiện tại](#giới-hạn-hiện-tại)
- [Xử lý lỗi thường gặp](#xử-lý-lỗi-thường-gặp)

## Tổng quan kiến trúc

```mermaid
flowchart LR
    Browser[Trình duyệt] -->|Trang demo và request| API[FastAPI]
    API --> Text[Text to video]
    API --> Speech[Speech to video]
    API --> Video[Video VSL to Text]

    Text --> Normalize[Chọn nhãn: Ollama hoặc longest-match]
    Speech --> Whisper[Whisper]
    Whisper --> Normalize
    Normalize --> Dict[Từ điển CSV]
    Dict --> Clips[MP4 trong dataset]
    Clips --> FFmpeg[FFmpeg nối clip]
    FFmpeg --> Result[MP4 đã ghép và video_url]

    Video --> Preprocess[Tiền xử lý video]
    Preprocess --> VideoMAE[VideoMAE: 100 nhãn]
    VideoMAE --> Labels[Lọc confidence và gộp nhãn]
    Labels --> Ollama[Ollama tùy chọn]
    Ollama --> Sentence[Câu tiếng Việt]
    Labels --> Raw[Fallback: nhãn thô]
    Sentence --> Response[JSON response]
    Raw --> Response
```

| Thành phần | Module | Vai trò |
|---|---|---|
| HTTP API và kiểm tra request | app/main.py | Nhận JSON/file upload, giới hạn kích thước/định dạng, trả response JSON hoặc video. |
| Từ điển VSL | data/kaggle_metadata/labels.csv, app/text_to_vsl_video.py | Ánh xạ nhãn LABEL với tên video VIDEO; tìm cụm khớp và chọn clip. |
| Chuẩn hóa câu bằng LLM | app/ollama_normalizer.py | (Tùy chọn) Chọn chuỗi nhãn có trong danh sách ứng viên hoặc tạo câu từ nhãn nhận diện. |
| Nhận dạng lời nói | app/speech_recognizer.py | Whisper chuyển âm thanh tiếng Việt thành văn bản. |
| Lắp video | app/text_to_vsl_video.py | imageio-ffmpeg cung cấp FFmpeg để chuẩn hóa kích thước/tốc độ khung hình và nối clip. |
| Tiền xử lý video ký hiệu | app/video_preprocessor.py | Tìm khoảng có bàn tay và vị trí bàn tay bằng MediaPipe nếu có model asset. |
| Phân loại video ký hiệu | app/recognizer.py | VideoMAE dự đoán một trong 100 nhãn đã học. |
| Dịch video thành câu | app/video_to_text.py | Chia video thành đoạn, lọc/gộp nhãn và hậu xử lý thành văn bản. |
| Kiểm chứng landmark | app/landmark_verifier.py | Nhánh hỗ trợ tùy chọn dùng landmark/DTW và ví dụ gán nhãn để cứu một số dự đoán yếu. |

Whisper, VideoMAE và Ollama đều không cần tải trong giai đoạn import ứng dụng. Whisper và VideoMAE được nạp ở lần đầu gọi chức năng tương ứng; Ollama là dịch vụ cloud và cần key nếu muốn dùng bước LLM.

## Luồng Text → video VSL

Đây là pipeline chính để xem một từ/câu tiếng Việt dưới dạng chuỗi clip ký hiệu. **Ollama không bắt buộc**: nếu không có key hoặc dịch vụ LLM lỗi, hệ thống tự dùng cách ghép khớp dài nhất trong từ điển.

```mermaid
flowchart TD
    A[Request: text, exact] --> B{exact = true?}

    B -->|Có| C[Chuẩn hóa khóa tìm kiếm]
    C --> D{Có nhãn khớp chính xác trong CSV?}
    D -->|Có| M[Chọn một nhãn và video]
    D -->|Không| E404[HTTP 404: không có nhãn khớp]

    B -->|Không| F[Tìm tối đa 250 nhãn ứng viên trong CSV]
    F --> G{Ollama trả về nhãn hợp lệ?}
    G -->|Có| H[Kiểm tra nhãn có thuộc từ điển]
    H --> I{Có ít nhất một nhãn hợp lệ?}
    I -->|Có| J[Dùng các nhãn Ollama chọn]
    I -->|Không| K[Fallback longest-match]
    G -->|Thiếu key hoặc lỗi| K
    K --> L[Ghép cụm CSV dài nhất; ghi lại từ chưa khớp]

    J --> N{Có nhãn để tạo video?}
    L --> N
    M --> O[Đọc MP4 đầu tiên cho mỗi nhãn]
    N -->|Không| E502[HTTP 502: không tìm được nhãn]
    N -->|Có| O
    O --> P{Tối đa 30 clip và file có sẵn?}
    P -->|Không| E[Trả lỗi giới hạn hoặc thiếu dataset]
    P -->|Có| Q[FFmpeg chuẩn hóa và nối clip]
    Q --> R[Lưu cache trong static/generated]
    R --> S[Trả labels, unknown_words, clips, video_url]
```

### Chế độ chính xác (exact=true)

Chế độ này tra toàn bộ nội dung như **một nhãn duy nhất**, không gọi Ollama, không chia câu và không thay từ bằng nhãn gần giống. Hợp với việc tra một từ/cụm từ trong bài học. Ví dụ “địa chỉ” trả clip của chính nhãn đó. Nếu từ không có trong từ điển, API trả HTTP 404. Giá trị “0” được quy về nhãn “0 (số không)” nếu nhãn này có trong CSV.

### Chế độ câu (exact=false, mặc định)

1. Chuẩn hóa văn bản để tra cứu (Unicode NFC, không phân biệt hoa/thường, bỏ dấu câu và gộp khoảng trắng).
2. Tạo tối đa 250 nhãn ứng viên bằng mức trùng từ, cụm khớp chính xác và điểm gần đúng.
3. Nếu cấu hình được Ollama Cloud, gửi câu và danh sách ứng viên cho model. Model được yêu cầu chỉ chọn nhãn có sẵn, ưu tiên cụm dài và không tự tạo nhãn mới.
4. Nếu thiếu API key, Ollama trả lỗi hoặc output không có nhãn hợp lệ, dùng thuật toán **longest match**: tại mỗi vị trí, tìm cụm từ dài nhất có trong từ điển rồi chuyển sang vị trí kế tiếp.
5. Từ không được ghép vẫn được liệt kê trong unknown_words; hệ thống vẫn có thể tạo video từ các nhãn tìm thấy, miễn là có ít nhất một nhãn.
6. Với mỗi nhãn, lấy video đầu tiên được ghi trong CSV. FFmpeg chuyển clip về cùng kích thước/tốc độ khung hình rồi nối theo thứ tự.
7. File kết quả được lưu trong static/generated/; response trả video_url để trình duyệt phát.

Video kết quả được cache theo tên các clip. Gửi lại cùng chuỗi nhãn sẽ dùng file đã ghép nếu file đó còn tồn tại.

## Luồng Speech → video VSL

    file âm thanh
       → kiểm tra phần mở rộng, dung lượng và file rỗng
       → ghi file tạm
       → FFmpeg giải mã về mono, 16 kHz
       → Whisper (mặc định openai/whisper-small) nhận dạng tiếng Việt
       → gửi transcript qua pipeline Text → video ở trên
       → trả transcript + labels + clips + video_url

File tạm được xóa sau khi xử lý. Luồng này cần thư viện ML và model Whisper; nó không thể chạy chỉ với CSV/video. Nếu Ollama không có key thì **bước sau Whisper** vẫn có thể dùng longest-match fallback.

Định dạng được API chấp nhận: WAV, MP3, M4A, AAC, OGG, WebM, MP4. Kích thước tối đa 25 MB.

## Luồng video VSL → Text

    video upload (≤100 MB, ≤120 giây)
       → đọc thời lượng và lấy hoạt động bàn tay (MediaPipe nếu có asset)
       → chia thành N đoạn thời gian
       → lấy 16 frame mỗi đoạn, crop vuông quanh vùng bàn tay
       → VideoMAE dự đoán top-3 lớp cho từng đoạn
       → giữ nhãn tốt nhất nếu confidence ≥ min_confidence
       → bỏ nhãn trùng liền nhau
       → nếu không có nhãn đạt ngưỡng: thử landmark verifier (nếu có model/support data)
       → Ollama tạo câu; nếu thiếu/lỗi, trả chuỗi nhãn thô

expected_signs > 0 đặt số đoạn theo người dùng cung cấp. Khi bằng 0, hệ thống ước tính số đoạn bằng thời lượng hoạt động chia cho segment_seconds, làm tròn và giới hạn tối đa 30 đoạn. Nếu không tìm được nhãn nào sau lọc và bước kiểm chứng, API trả lỗi 422.

Model star092304/vi-sign-language-videomae-base chỉ phân loại **100 lớp**. MediaPipe có thể xác định đoạn hoạt động và tâm hai bàn tay, nhưng không thay thế model phân loại. Asset models/hand_landmarker.task là tùy chọn; nếu không có, pipeline bỏ qua bước tìm tay và dùng toàn thời lượng video.

## Cài đặt

Yêu cầu Python 3.11 trở lên. Tạo môi trường ảo và cài bộ phụ thuộc đầy đủ để chạy cả API, xử lý video và model ML:

    python3.11 -m venv .venv
    source .venv/bin/activate
    python -m pip install --upgrade pip
    pip install -r requirements-ml.txt

Windows PowerShell:

    py -3.11 -m venv .venv
    .venv\Scripts\Activate.ps1
    python -m pip install --upgrade pip
    pip install -r requirements-ml.txt

requirements-ml.txt bao gồm requirements.txt, PyTorch, Transformers, OpenCV, MediaPipe và các thư viện nhận diện. Lần đầu gọi Whisper/VideoMAE, Hugging Face sẽ tải trọng số về cache; cần kết nối Internet và có đủ dung lượng đĩa. Có thể chạy riêng API cơ bản với requirements.txt cùng OpenCV và NumPy, nhưng các luồng nhận dạng ML sẽ chưa hoạt động.

## Dataset video

Dataset tham chiếu: [VSL - Vietnamese Sign Languages trên Kaggle](https://www.kaggle.com/datasets/aresusayhi/vsl-vietnamese-sign-languages). Dữ liệu gốc có 4.362 video. Repo đã kèm data/kaggle_metadata/labels.csv; file này là chỉ mục nhãn/tên video, không chứa video.

Cấu trúc thư mục mà dịch vụ tìm kiếm:

    data/
    ├── kaggle_metadata/
    │   └── labels.csv
    └── kaggle_dataset/
        └── videos/
            ├── D0001N.mp4
            └── ...

Tải video theo danh sách CSV bằng script đi kèm:

    source .venv/bin/activate
    python scripts/download_kaggle_dataset.py

Script tải các tên duy nhất trong cột VIDEO và lưu vào data/kaggle_dataset/videos/. Mặc định script tải từng clip từ máy chủ QIPEDC; có thể tiếp tục chạy sau khi bị ngắt vì các file hoàn chỉnh đã có sẽ được bỏ qua. Tải đủ bộ cần khoảng vài GB dung lượng trống. Đếm file sau khi tải:

    find data/kaggle_dataset/videos -type f -name '*.mp4' | wc -l

Kết quả mong đợi là 4362. Không cần tải lại labels.csv. Nếu muốn dùng Kaggle CLI thay cho nguồn mặc định của script, cài và đăng nhập Kaggle CLI, sau đó đặt VSL_DOWNLOAD_SOURCE=kaggle trước khi chạy script.

Video dataset và video kết quả nằm trong .gitignore; không được commit cùng mã nguồn.

## Cấu hình Ollama Cloud (tùy chọn)

Ollama hỗ trợ hai việc: (1) chọn nhãn phù hợp hơn cho câu dài ở Text/Speech → video; (2) diễn đạt chuỗi nhãn từ Video → Text thành câu tiếng Việt. Nó **không lưu video, không thay thế từ điển CSV, và không phải điều kiện để ghép một clip exact**.

1. Tạo API key trong trang cài đặt Ollama Cloud.
2. Tạo file .env từ mẫu và điền key:

    cp .env.example .env

Nội dung .env:

    OLLAMA_API_KEY=your_key_here
    OLLAMA_HOST=https://ollama.com
    OLLAMA_MODEL=gpt-oss:120b

OLLAMA_HOST và OLLAMA_MODEL có giá trị mặc định; API key là tùy chọn. Không commit .env, không đưa API key vào frontend hoặc chia sẻ key công khai. Sau khi sửa .env, khởi động lại API để cấu hình model/host mới được nạp.

### Hành vi khi không có key

| Chức năng | Khi không cấu hình Ollama |
|---|---|
| Text → video, exact=true | Tra đúng một nhãn trong CSV, không gọi Ollama. |
| Text → video, exact=false | Ghép cụm dài nhất từ từ điển; các từ không ghép được ghi trong unknown_words. |
| Speech → video | Whisper nhận transcript, sau đó dùng cùng fallback từ điển như Text → video. |
| Video → Text | Trả các nhãn nhận diện được ghép bằng dấu phẩy, language_model là raw-labels-fallback. |

Fallback từ điển có thể giữ lại từ/ngữ chưa biết hoặc ghép câu chưa tự nhiên. Ollama giúp chọn nhãn theo ngữ cảnh, nhưng cũng chỉ được phép chọn trong danh sách ứng viên có sẵn.

## Chạy ứng dụng

Từ thư mục repo, kích hoạt môi trường ảo rồi chạy:

    source .venv/bin/activate
    uvicorn app.main:app --host 127.0.0.1 --port 8000

Trên Windows dùng lệnh uvicorn app.main:app --host 127.0.0.1 --port 8000 sau khi kích hoạt .venv.

- Demo: <http://127.0.0.1:8000>
- Swagger UI: <http://127.0.0.1:8000/docs>
- OpenAPI JSON: <http://127.0.0.1:8000/openapi.json>
- Health: <http://127.0.0.1:8000/health>
- Tình trạng model VSL: <http://127.0.0.1:8000/api/v1/models/vsl/status>
- Tình trạng model Speech: <http://127.0.0.1:8000/api/v1/models/speech/status>

Status có thể báo loaded=false trước khi model được dùng lần đầu; đây là nạp model theo yêu cầu, không có nghĩa ứng dụng chưa khởi động.

## API và cách thử

### Text → video

POST /api/v1/translate/text-to-vsl-video, Content-Type: application/json.

Từ/cụm chính xác, không cần Ollama:

    curl -X POST http://127.0.0.1:8000/api/v1/translate/text-to-vsl-video \
      -H 'Content-Type: application/json' \
      -d '{"text":"địa chỉ","exact":true}'

Câu nhiều nhãn, thử Ollama rồi tự fallback nếu thiếu key:

    curl -X POST http://127.0.0.1:8000/api/v1/translate/text-to-vsl-video \
      -H 'Content-Type: application/json' \
      -d '{"text":"địa chỉ tỉnh"}'

Request có text dài 1–1000 ký tự và exact tùy chọn (mặc định false). Response có dạng:

    {
      "normalized_text": "địa chỉ tỉnh",
      "labels": ["địa chỉ", "tỉnh"],
      "unknown_words": [],
      "model": "longest-match-fallback",
      "clips": [
        {"label": "địa chỉ", "filename": "D0001N.mp4"},
        {"label": "tỉnh", "filename": "D0002.mp4"}
      ],
      "video_url": "/static/generated/<cache-key>.mp4"
    }

model sẽ là dataset-exact ở chế độ exact, tên Ollama khi LLM chọn nhãn, hoặc longest-match-fallback khi dùng từ điển. Backend/UI nên dùng labels, unknown_words, clips và phát video tại video_url. Tối đa 30 nhãn/clip cho một lần ghép.

### Speech → video

POST /api/v1/translate/speech-to-vsl-video, multipart/form-data:

    curl -X POST http://127.0.0.1:8000/api/v1/translate/speech-to-vsl-video \
      -F 'file=@ghi-am.wav'

Response tương tự Text → video và bổ sung transcript, speech_model.

### Video → Text

POST /api/v1/translate/video-to-text, multipart/form-data:

    curl -X POST http://127.0.0.1:8000/api/v1/translate/video-to-text \
      -F 'file=@video-vsl.mp4' \
      -F 'expected_signs=2' \
      -F 'segment_seconds=4' \
      -F 'min_confidence=0.35'

| Tham số | Mặc định | Phạm vi | Ý nghĩa |
|---|---:|---:|---|
| expected_signs | 0 | 0–30 | Số ký hiệu đã biết; 0 bật ước lượng tự động. |
| segment_seconds | 4.0 | 1–15 giây | Thời lượng ước tính của mỗi ký hiệu khi tự chia. |
| min_confidence | 0.35 | 0–1 | Ngưỡng confidence để giữ nhãn dự đoán tốt nhất của mỗi đoạn. |

Response trả text, labels, segments (thời điểm, confidence, top predictions, nhãn được nhận hay bị loại), thời lượng video và tên model.

### Từ điển và clip

- GET /api/v1/vocabulary/summary: số mục từ điển, danh sách 100 nhãn VideoMAE và ví dụ nhãn.
- GET /api/v1/vocabulary/search?q=địa%20chỉ: tìm nhãn gần với truy vấn.
- GET /api/v1/vocabulary/word/{word}: tra một nhãn hoặc nhận gợi ý.
- POST /api/v1/translate/segment-sentence với {"text":"..."}: xem các token nào khớp từ điển, trước khi tạo video.
- GET /api/v1/videos/clips/{filename}: phát clip gốc trong dataset.
- GET /static/generated/{filename}: phát video đã ghép.

## Cấu trúc thư mục

    app/
      main.py                 # FastAPI routes, validate request/response
      text_to_vsl_video.py    # CSV dictionary, text matching, clip lookup, FFmpeg
      ollama_normalizer.py    # Ollama Cloud requests và chuẩn hóa nhãn/câu
      speech_recognizer.py    # Whisper speech-to-text
      video_to_text.py        # Chia đoạn, phân loại, lọc và ghép nhãn
      recognizer.py           # VideoMAE classifier (lazy-load)
      video_preprocessor.py   # Phát hiện hoạt động tay/crop frame
      landmark_verifier.py    # Kiểm chứng phụ bằng landmark và DTW
    data/
      kaggle_metadata/labels.csv          # Chỉ mục VIDEO ↔ LABEL (được commit)
      kaggle_dataset/videos/*.mp4         # Clip gốc (tải riêng, gitignored)
      recognition_examples/*.npz          # Ví dụ landmark hỗ trợ nếu có
    static/
      index.html                           # Demo frontend
      generated/*.mp4                     # Video ghép (sinh khi gọi API, gitignored)
    scripts/
      download_kaggle_dataset.py           # Tải clip theo danh sách CSV

## Giới hạn hiện tại

- **VideoMAE chỉ có 100 lớp**, trong khi CSV có hàng nghìn nhãn. Dataset đầy đủ giúp phát clip Text/Speech → video cho nhiều nhãn; nó **không tự mở rộng** lớp nhận diện Video → Text.
- Video đầu vào được chia theo thời gian, không phát hiện ranh giới ngôn ngữ tự nhiên. Nên nhập expected_signs nếu biết số ký hiệu.
- Nhận dạng ngôn ngữ ký hiệu là nhận dạng ngôn ngữ theo tay/mặt/ngữ cảnh. Nối các clip từ vựng hoặc chuyển nhãn rời rạc thành một câu không tương đương dịch VSL đầy đủ về ngữ pháp.
- Longest-match là fallback dựa trên từ điển. Nó không hiểu đầy đủ ngữ nghĩa, có thể ghép sai cụm trong câu dài và để từ không hỗ trợ trong unknown_words.
- Ollama chỉ chọn nhãn trong danh sách ứng viên được đưa vào; nếu nhãn thật bị thiếu khỏi ứng viên, LLM cũng không thể chọn nó.
- Whisper và VideoMAE cần cài dependencies ML và tải model. Máy thiếu RAM/VRAM hoặc mạng có thể làm lần nạp đầu lâu hoặc thất bại.
- Bộ dataset/video kết quả không được đưa vào Git. Mỗi máy chạy demo cần tải riêng các MP4 vào đúng cấu trúc.

## Xử lý lỗi thường gặp

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| Thiếu OLLAMA_API_KEY | Chưa cấu hình key. Với Text → video, service sẽ thử fallback từ điển; với Video → Text, câu trả về có thể là nhãn thô. | Cấu hình .env nếu muốn dùng LLM; nếu demo một nhãn, đặt exact=true. |
| Thiếu <tên>.mp4 hoặc Clip không tồn tại | Clip chưa tải hoặc đặt sai thư mục. | Chạy python scripts/download_kaggle_dataset.py; kiểm tra data/kaggle_dataset/videos/. |
| Text → video trả unknown_words | Không có nhãn khớp chính xác/cụm từ trong CSV, hoặc fallback không hiểu ngữ cảnh. | Tra /api/v1/vocabulary/search; thử từ/cụm gần với nhãn dataset hoặc cấu hình Ollama. |
| Model chưa sẵn sàng khi gửi video | Thiếu PyTorch/Transformers/OpenCV, không tải được model, hoặc bộ nhớ không đủ. | Cài requirements-ml.txt, kiểm tra kết nối Hugging Face và endpoint /api/v1/models/vsl/status. |
| Video → Text không thấy tay | Không cài MediaPipe, không có models/hand_landmarker.task, hoặc tay bị che/khuất. | Quay rõ hai tay và nửa thân trên; tùy chọn cài asset MediaPipe tương thích. |
| FFmpeg không ghép được | Thiếu clip hợp lệ hoặc file video nguồn lỗi. | Kiểm tra clip .mp4, quyền ghi static/generated/ và log lỗi server. |
