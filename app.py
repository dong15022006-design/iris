from fastapi import FastAPI, Request, Form, Depends, HTTPException
from fastapi.responses import HTMLResponse, RedirectResponse
from fastapi.templating import Jinja2Templates
from starlette.middleware.sessions import SessionMiddleware
from sqlalchemy import create_engine, Column, Integer, String
from sqlalchemy.orm import declarative_base, sessionmaker
from fastapi.staticfiles import StaticFiles
import joblib
import os
import hashlib

# Khởi tạo app
app = FastAPI(title="Iris Classification API")
app.add_middleware(SessionMiddleware, secret_key="chuoi-bi-mat-cuc-ky-an-toan")

# THÊM DÒNG NÀY ĐỂ HIỂN THỊ ẢNH TĨNH
app.mount("/static", StaticFiles(directory="static"), name="static")

# Load model
model = joblib.load("svm_model.pkl")

# Đường dẫn templates
base_dir = os.path.dirname(os.path.abspath(__file__))
templates = Jinja2Templates(directory=os.path.join(base_dir, "templates"))

# ---------------------------------------------------------
# CẤU HÌNH CƠ SỞ DỮ LIỆU SQL (SQLite)
# ---------------------------------------------------------
DATABASE_URL = "sqlite:///./users.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

# Định nghĩa bảng User
class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    email = Column(String, unique=True, index=True)
    password = Column(String)

# Tạo bảng nếu chưa có
Base.metadata.create_all(bind=engine)

# Hàm lấy DB session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

# Hàm mã hóa mật khẩu
def hash_password(password):
    return hashlib.sha256(password.encode()).hexdigest()

# ---------------------------------------------------------
# CÁC ROUTE GIAO DIỆN
# ---------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
def home(request: Request):
    if "user" not in request.session:
        return RedirectResponse(url="/login", status_code=303)
    return templates.TemplateResponse(request=request, name="index.html")

@app.get("/login", response_class=HTMLResponse)
def login_page(request: Request):
    if "user" in request.session:
        return RedirectResponse(url="/", status_code=303)
    return templates.TemplateResponse(request=request, name="login.html")

@app.post("/login")
async def login(request: Request, email: str = Form(...), password: str = Form(...), db: SessionLocal = Depends(get_db)):
    hashed_pw = hash_password(password)
    user = db.query(User).filter(User.email == email, User.password == hashed_pw).first()
    
    if user:
        request.session["user"] = email
        return RedirectResponse(url="/", status_code=303)
    else:
        return templates.TemplateResponse(
            request=request, name="login.html", 
            context={"error": "Sai email hoặc mật khẩu!"}
        )

@app.post("/register")
async def register(request: Request, email: str = Form(...), password: str = Form(...), db: SessionLocal = Depends(get_db)):
    existing_user = db.query(User).filter(User.email == email).first()
    if existing_user:
        return templates.TemplateResponse(
            request=request, name="login.html", 
            context={"error": "Email này đã được đăng ký!"}
        )
        
    new_user = User(email=email, password=hash_password(password))
    db.add(new_user)
    db.commit()
    db.refresh(new_user)
    
    request.session["user"] = email
    return RedirectResponse(url="/", status_code=303)

@app.get("/logout")
def logout(request: Request):
    request.session.clear()
    return RedirectResponse(url="/login", status_code=303)

# ---------------------------------------------------------
# API DỰ ĐOÁN VÀ TRANG KẾT QUẢ
# ---------------------------------------------------------
FLOWER_INFO = {
    "setosa": {
        "img": "/static/images/setosa.jpg",
        "desc": "Iris Setosa là loài hoa nhỏ nhắn, thường mọc ở vùng khí hậu lạnh. Đặc trưng bởi những cánh hoa nhỏ, màu tím nhạt hoặc xanh dương."
    },
    "versicolor": {
        "img": "/static/images/versicolor.jpg",
        "desc": "Iris Versicolor (Blue Flag) có nguồn gốc từ Bắc Mỹ. Loài hoa này nổi bật với sự pha trộn độc đáo giữa màu xanh lam và tím trên cánh hoa."
    },
    "virginica": {
        "img": "/static/images/virginica.jpg",
        "desc": "Iris Virginica là loài hoa lớn, phát triển mạnh mẽ ở vùng đất ngập nước. Cánh hoa rộng, màu tím đậm mang vẻ đẹp kiêu sa và quyến rũ."
    }
}

@app.post("/predict")
async def predict(
    request: Request, 
    sepal_length: float = Form(...), 
    sepal_width: float = Form(...), 
    petal_length: float = Form(...), 
    petal_width: float = Form(...)
):
    # Kiểm tra đăng nhập
    if "user" not in request.session:
        return RedirectResponse(url="/login", status_code=303)
        
    features = [[sepal_length, sepal_width, petal_length, petal_width]]
    prediction_id = int(model.predict(features)[0])
    
    species_dict = {0: "setosa", 1: "versicolor", 2: "virginica"}
    species_name = species_dict[prediction_id]
    
    flower_data = FLOWER_INFO[species_name]
    
    # Trả về trang result.html
    return templates.TemplateResponse(
        request=request, 
        name="result.html", 
        context={
            "prediction": species_name,
            "flower_img": flower_data["img"],
            "description": flower_data["desc"]
        }
    )