import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, messagebox

class RansacAlignmentApp:
    def __init__(self, root):
        self.root = root
        self.root.title("RANSAC Feature-Based Alignment")
        self.root.geometry("400x250")
        
        self.img1_path = None
        self.img2_path = None
        
        # Giao diện đồ họa thao tác bằng chuột
        self.btn_img1 = tk.Button(root, text="Tải ảnh gốc (Nguồn)", command=self.load_img1, width=30)
        self.btn_img1.pack(pady=15)
        
        self.btn_img2 = tk.Button(root, text="Tải ảnh tham chiếu (Đích)", command=self.load_img2, width=30)
        self.btn_img2.pack(pady=15)
        
        self.btn_align = tk.Button(root, text="Căn chỉnh bằng RANSAC", command=self.align_images, width=30, bg="lightblue")
        self.btn_align.pack(pady=15)

    def load_img1(self):
        self.img1_path = filedialog.askopenfilename(title="Chọn ảnh gốc")
        if self.img1_path:
            messagebox.showinfo("Thành công", "Đã tải ảnh gốc thành công!")

    def load_img2(self):
        self.img2_path = filedialog.askopenfilename(title="Chọn ảnh tham chiếu")
        if self.img2_path:
            messagebox.showinfo("Thành công", "Đã tải ảnh tham chiếu thành công!")

    def align_images(self):
        if not self.img1_path or not self.img2_path:
            messagebox.showwarning("Lỗi", "Vui lòng tải đủ 2 ảnh trước khi căn chỉnh!")
            return

        # 1. Đọc ảnh và chuyển sang ảnh xám
        img1 = cv2.imdecode(np.fromfile(self.img1_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        img2 = cv2.imdecode(np.fromfile(self.img2_path, dtype=np.uint8), cv2.IMREAD_COLOR)
        
        gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

        # 2. Trích xuất đặc trưng bằng ORB (Oriented FAST and Rotated BRIEF)
        orb = cv2.ORB_create(nfeatures=5000)
        kp1, des1 = orb.detectAndCompute(gray1, None)
        kp2, des2 = orb.detectAndCompute(gray2, None)

        # 3. Ghép nối các đặc trưng (Feature Matching)
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        matches = sorted(matches, key=lambda x: x.distance)

        # Lấy tọa độ của các điểm đã được ghép nối
        src_pts = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

        # 4. THUẬT TOÁN RANSAC: Ước tính ma trận Homography để xử lý outliers
        # Hàm cv2.findHomography sử dụng RANSAC để tính toán ma trận biến đổi
        M, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        # 5. Căn chỉnh ảnh (Warping)
        h, w, channels = img2.shape
        aligned_img = cv2.warpPerspective(img1, M, (w, h))

        # Hiển thị kết quả
        cv2.imshow("Anh Goc", img1)
        cv2.imshow("Anh Tham Chieu", img2)
        cv2.imshow("Anh Đa Can Chinh (RANSAC)", aligned_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    root = tk.Tk()
    app = RansacAlignmentApp(root)
    root.mainloop()