import os
import re
import subprocess
import zipfile

def find_split_archives(root_dir):
    """遞迴尋找當前資料夾下的 .001 檔案"""
    split_archives = []
    for dirpath, _, filenames in os.walk(root_dir):
        for filename in filenames:
            if filename.endswith('.001'):
                full_path = os.path.join(dirpath, filename)
                split_archives.append(full_path)
    return split_archives

def get_all_parts(first_part):
    """根據 .001 檔案，尋找所有連續的分割檔案 (002, 003...)"""
    parts = [first_part]
    base_path = first_part[:-4] # 移除 '.001'
    
    counter = 2
    while True:
        next_part = f"{base_path}.{counter:03d}"
        if os.path.exists(next_part):
            parts.append(next_part)
            counter += 1
        else:
            break
            
    return parts

def extract_7z_split(first_part, output_dir):
    """使用系統安裝的 7-Zip 指令列工具解壓縮 .7z.001"""
    try:
        # -y 自動確認所有提示
        # -o 設定輸出目錄
        result = subprocess.run(
            ['7z', 'x', first_part, f'-o{output_dir}', '-y'],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        if result.returncode == 0:
            return True
        else:
            print(f"❌ 7-Zip 解壓失敗: {result.stderr}")
            return False
    except FileNotFoundError:
        print("❌ 系統找不到 '7z' 指令。請確保已安裝 7-Zip 並將其加入系統環境變數 (PATH)。")
        return False

def extract_zip_split(parts, output_dir):
    """手動合併 .zip.001, .zip.002 ... 並使用標準庫解壓縮"""
    # 建立臨時的完整 zip 檔案名稱
    temp_combined_zip = os.path.join(output_dir, "temp_combined_archive.zip")
    
    try:
        # 1. 合併所有分割檔案
        print(f"📦 正在合併 {len(parts)} 個分割檔案...")
        with open(temp_combined_zip, 'wb') as outfile:
            for part in parts:
                with open(part, 'rb') as infile:
                    outfile.write(infile.read())
                    
        # 2. 解壓縮合併後的檔案
        print(f"🔓 正在解壓縮至: {output_dir}")
        with zipfile.ZipFile(temp_combined_zip, 'r') as zip_ref:
            zip_ref.extractall(output_dir)
            
        return True
    except Exception as e:
        print(f"❌ Zip 解壓失敗: {e}")
        return False
    finally:
        # 3. 刪除臨時合併的檔案
        if os.path.exists(temp_combined_zip):
            os.remove(temp_combined_zip)

def main():
    # 取得程式碼當前所在的資料夾路徑
    current_dir = os.getcwd()
    print(f"🔍 開始掃描資料夾: {current_dir}\n")
    
    first_parts = find_split_archives(current_dir)
    
    if not first_parts:
        print("💡 未發現任何 .001 分割壓縮檔。")
        return

    for first_part in first_parts:
        target_dir = os.path.dirname(first_part)
        filename = os.path.basename(first_part)
        
        print(f"找到分卷起點: {filename} (於 {target_dir})")
        
        # 找出所有相關的分卷
        all_parts = get_all_parts(first_part)
        print(f"   ➔ 偵測到連續分卷數量: {len(all_parts)} 個檔案")
        
        # 判斷是 .7z.001 還是 .zip.001
        if first_part.lower().endswith('.7z.001'):
            print("   ➔ 偵測為 7-Zip 分割格式，嘗試調用系統 7z...")
            success = extract_7z_split(first_part, target_dir)
        else:
            print("   ➔ 偵測為 標準 Zip 分割格式，嘗試內建合併解壓...")
            success = extract_zip_split(all_parts, target_dir)
            
        if success:
            print(f"✨ 成功解壓縮: {filename}\n")
        else:
            print(f"⚠️ 處理失敗: {filename}\n")

if __name__ == "__main__":
    main()
