#!/usr/bin/env python3

import rarfile
import itertools
import time
from tqdm import tqdm
import os
import sys
import string
import platform
import numpy as np
import cupy as cp
from numba import cuda, jit
from concurrent.futures import ThreadPoolExecutor
import threading
import psutil
import warnings
import math
warnings.filterwarnings('ignore')

class RARCracker:
    def __init__(self):
        self.banner = """
╔═══════════════════════════════════════╗
║         RAR ŞİFRE KIRICI v5.1        ║
║    Sayı ve Harfli Şifreler İçin      ║
║   Maximum Performans GPU Versiyon     ║
║     (3-20 Hane Optimizasyonu)        ║
╚═══════════════════════════════════════╝
"""
        # Sistem optimizasyonları
        self.setup_system()
        
        # Windows/Mac yolu ayarla
        if platform.system() == 'Windows':
            rarfile.UNRAR_TOOL = r"C:\Program Files\WinRAR\UnRAR.exe"
            self.target_rar = os.path.expanduser("~\\Desktop\\106-mid-questions.rar")
        else:
            rarfile.UNRAR_TOOL = "/opt/homebrew/bin/unar"
            self.target_rar = os.path.expanduser("~/Desktop/106-mid-questions.rar")
            
        rarfile.PATH_SEP = '\\' if platform.system() == 'Windows' else '/'
        
        # GPU optimizasyonları
        self.setup_gpu()
        
        # Karakter setini oluştur ve GPU'ya yükle
        self.chars = string.digits + string.ascii_lowercase + string.ascii_uppercase
        self.char_array = cp.array(list(self.chars), dtype='U1')
        
        # Dinamik performans ayarları
        self.setup_dynamic_config()
        
        # Thread havuzu - CPU çekirdek sayısı x4 (uzun şifreler için)
        self.thread_pool = ThreadPoolExecutor(max_workers=psutil.cpu_count(logical=True) * 4)
        
        # Ön belleğe alma
        self.setup_cache()

    def setup_system(self):
        """Sistem seviyesi optimizasyonları"""
        if platform.system() == 'Windows':
            # Windows için process önceliğini yükselt
            import win32api, win32process, win32con
            handle = win32api.GetCurrentProcess()
            win32process.SetPriorityClass(handle, win32process.HIGH_PRIORITY_CLASS)
        else:
            # UNIX sistemler için nice değerini ayarla
            os.nice(-20)
        
        # CPU önbelleğini ısıt
        psutil.Process().cpu_affinity(list(range(psutil.cpu_count())))

    def setup_dynamic_config(self):
        """Dinamik performans ayarları"""
        # GPU bellek durumuna göre chunk boyutunu ayarla
        available_memory = self.gpu_info['total_memory'] * 0.8  # GPU belleğinin %80'ini kullan
        self.chunk_size = min(
            65536,  # Maksimum chunk boyutu
            max(16384, int(available_memory * 1024 * 1024 * 1024 / (20 * 8)))  # 20 karakterlik şifreler için
        )
        
        # GPU özelliklerine göre thread ayarları
        self.threads_per_block = min(
            1024,  # Maksimum thread sayısı
            self.gpu_info['max_threads_per_block']
        )
        
        # CUDA stream sayısını GPU özelliklerine göre ayarla
        self.stream_count = min(
            16,  # Maksimum stream sayısı
            self.gpu_info['multiprocessor_count']
        )
        
        # Stream havuzunu oluştur
        self.streams = [cp.cuda.Stream() for _ in range(self.stream_count)]
        
        # Bellek yönetimi için ek ayarlar
        self.max_batch_multiplier = max(1, min(
            4,  # Maksimum çarpan
            int(available_memory / 4)  # Her GB bellek için 1 çarpan
        ))

    def setup_cache(self):
        """Gelişmiş ön belleğe alma"""
        # RAR dosyasını önceden yükle
        self.rar_file = rarfile.RarFile(self.target_rar)
        
        # GPU belleğini ısıt ve optimize et
        self.warmup_gpu()
        
        # CUDA kernel'i derle ve optimize et
        self.compile_cuda_kernels()
        
        # Karakter seti önbelleği
        self.setup_char_cache()

    def setup_char_cache(self):
        """Karakter seti önbelleği"""
        # Sık kullanılan karakter kombinasyonlarını önbelleğe al
        self.char_combinations = {}
        for length in range(1, 4):  # 1-3 karakterli kombinasyonlar
            combs = [''.join(p) for p in itertools.product(self.chars, repeat=length)]
            self.char_combinations[length] = cp.array(combs, dtype='U' + str(length))

    def warmup_gpu(self):
        """GPU ısıtma ve optimizasyon"""
        # GPU belleğini ısıt
        warmup_sizes = [
            (1024, 1024),
            (2048, 2048),
            (4096, 4096)
        ]
        
        for size in warmup_sizes:
            data = cp.zeros(size, dtype=cp.float32)
            data.sum()
            del data
            
        # Bellek havuzunu optimize et
        cp.get_default_memory_pool().free_all_blocks()

    def compile_cuda_kernels(self):
        """CUDA kernellerini önceden derle"""
        dummy_passwords = cp.array(['test'] * 100, dtype='U64')
        dummy_results = cp.zeros(100, dtype=cp.int32)
        dummy_lens = cp.array([4] * 100, dtype=cp.int32)
        
        threads_per_block = 256
        blocks = (100 + threads_per_block - 1) // threads_per_block
        
        # Kernel'i ısıt
        self.try_passwords_gpu[blocks, threads_per_block](dummy_passwords, dummy_results, dummy_lens)
        cp.cuda.Stream.null.synchronize()

    def setup_gpu(self):
        """GPU optimizasyonları ve ayarları"""
        device = cp.cuda.Device(0)
        device.synchronize()
        
        # Bellek yönetimi optimizasyonları
        cp.cuda.set_allocator(cp.cuda.MemoryPool(cp.cuda.malloc_managed).malloc)
        
        # Otomatik tuning
        self.auto_tune_gpu(device)
        
        # GPU bilgilerini al
        self.gpu_info = {
            'name': device.name.decode('utf-8'),
            'compute_capability': device.compute_capability,
            'total_memory': device.mem_info[1] / (1024**3),  # GB cinsinden
            'max_threads_per_block': device.attributes['MaxThreadsPerBlock'],
            'max_shared_memory': device.attributes['MaxSharedMemoryPerBlock'],
            'multiprocessor_count': device.attributes['MultiProcessorCount']
        }

    def auto_tune_gpu(self, device):
        """GPU parametrelerini otomatik ayarla"""
        # GPU'nun özelliklerine göre optimum değerleri belirle
        if device.attributes['ComputeCapabilityMajor'] >= 7:
            # Volta ve üzeri mimariler için
            device.synchronize()
            cp.cuda.runtime.setDeviceCacheConfig(cp.cuda.runtime.cudaFuncCachePreferL1)
            
        # GPU bellek modunu ayarla
        if platform.system() == 'Windows':
            # Windows'ta TCC modu için
            try:
                cp.cuda.runtime.setDeviceFlags(cp.cuda.runtime.cudaDeviceScheduleYield)
            except:
                pass

    @cuda.jit
    def try_passwords_gpu(self, passwords, results, password_lens):
        """Optimize edilmiş CUDA kernel"""
        idx = cuda.grid(1)
        if idx < len(passwords):
            # Shared memory kullanımı
            shared_mem = cuda.shared.array(64, dtype=numba.uint8)
            
            try:
                password = passwords[idx][:password_lens[idx]]
                # Şifreyi shared memory'ye kopyala
                for i in range(min(64, len(password))):
                    shared_mem[i] = ord(password[i])
                cuda.syncthreads()
                
                if self.try_password_single((self.target_rar, password)):
                    results[idx] = 1
            except:
                pass

    def try_password_batch_gpu(self, password_chunk, stream_id=0):
        """Optimize edilmiş GPU şifre deneme"""
        with self.streams[stream_id]:
            try:
                # Pinned memory ve sayfa kilitli bellek kullan
                with cp.cuda.Device(0):
                    d_passwords = cp.array(password_chunk, dtype='U64')
                    d_results = cp.zeros(len(password_chunk), dtype=cp.int32)
                    d_lens = cp.array([len(p) for p in password_chunk], dtype=cp.int32)
                
                # Optimize edilmiş grid ve block boyutları
                threads_per_block = self.threads_per_block
                blocks = min(
                    65535,  # CUDA maksimum grid boyutu
                    (len(password_chunk) + threads_per_block - 1) // threads_per_block
                )
                
                # Shared memory boyutu - uzun şifreler için optimize edilmiş
                shared_mem_size = min(
                    self.gpu_info['max_shared_memory'],
                    max(64, min(256, max([len(p) for p in password_chunk]))) * threads_per_block
                )
                
                # GPU kerneli çalıştır
                self.try_passwords_gpu[blocks, threads_per_block, stream_id, shared_mem_size](
                    d_passwords, d_results, d_lens
                )
                
                # Sonuçları kontrol et
                results = cp.asnumpy(d_results)
                success_idx = np.where(results == 1)[0]
                
                if len(success_idx) > 0:
                    return password_chunk[success_idx[0]]
                    
            except cp.cuda.runtime.CUDARuntimeError:
                # GPU hatası durumunda belleği temizle
                cp.get_default_memory_pool().free_all_blocks()
                
            return None

    def generate_passwords(self, length):
        """Optimize edilmiş şifre üretimi - uzun şifreler için"""
        total = len(self.chars) ** length
        
        # Uzun şifreler için batch boyutunu optimize et
        if length > 10:
            max_batch = min(
                134217728,  # 128M maksimum batch
                max(33554432, total // (self.gpu_info['multiprocessor_count'] * self.max_batch_multiplier))
            )
        else:
            max_batch = min(
                67108864,  # 64M normal batch
                max(16777216, total // self.gpu_info['multiprocessor_count'])
            )
        
        for start in range(0, total, max_batch):
            end = min(start + max_batch, total)
            indices = cp.arange(start, end, dtype=cp.int64)
            passwords = []
            
            # Vektörize edilmiş işlemler - optimize edilmiş
            for i in range(length):
                div = len(self.chars) ** (length - i - 1)
                idx = (indices // div) % len(self.chars)
                passwords.append(self.char_array.get()[idx])
            
            yield [''.join(p) for p in zip(*passwords)]

    def crack_rar(self, rar_path, min_length=3, max_length=20):
        """Ana şifre kırma fonksiyonu - uzun şifreler için optimize edilmiş"""
        print(f"\n🎮 GPU Bilgileri:")
        print(f"📊 GPU: {self.gpu_info['name']}")
        print(f"💾 GPU Bellek: {self.gpu_info['total_memory']:.1f} GB")
        print(f"⚡ CUDA Sürümü: {self.gpu_info['compute_capability']}")
        print(f"💪 Multiprocessor Sayısı: {self.gpu_info['multiprocessor_count']}")
        print(f"🧠 Thread/Block: {self.threads_per_block}")
        print(f"📈 CUDA Stream Sayısı: {self.stream_count}")
        print(f"📦 Chunk Boyutu: {self.chunk_size}")
        print(f"🔄 Batch Çarpanı: {self.max_batch_multiplier}")
        
        futures = []
        
        try:
            for length in range(min_length, max_length + 1):
                print(f"\n🔍 Denenen şifre uzunluğu: {length} haneli")
                total = len(self.chars) ** length
                print(f"📊 Bu uzunluk için toplam kombinasyon: {total:,}")
                
                # İlerleme çubuğu için toplam batch sayısını hesapla
                total_batches = math.ceil(total / self.chunk_size)
                
                with tqdm(total=total_batches, desc="İlerleme", 
                         bar_format='{l_bar}{bar}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}]') as pbar:
                    
                    for batch_id, password_batch in enumerate(self.generate_passwords(length)):
                        for chunk_start in range(0, len(password_batch), self.chunk_size):
                            chunk = password_batch[chunk_start:chunk_start + self.chunk_size]
                            stream_id = batch_id % self.stream_count
                            
                            future = self.thread_pool.submit(self.try_password_batch_gpu, chunk, stream_id)
                            futures.append(future)
                            
                            # Sonuçları kontrol et
                            completed_futures = [f for f in futures if f.done()]
                            for completed in completed_futures:
                                result = completed.result()
                                if result:
                                    self.thread_pool.shutdown(wait=False)
                                    return result
                                futures.remove(completed)
                                pbar.update(1)
                            
                            # GPU bellek kontrolü
                            if len(futures) > self.stream_count * 4:
                                done, futures = wait(futures, return_when=FIRST_COMPLETED)
                                for future in done:
                                    result = future.result()
                                    if result:
                                        return result
                                    pbar.update(1)
                
        except Exception as e:
            print(f"\n⚠️ Hata oluştu: {str(e)}")
            cp.get_default_memory_pool().free_all_blocks()
            
        finally:
            for future in futures:
                try:
                    result = future.result(timeout=1)
                    if result:
                        return result
                except:
                    pass
            
        return None

    def main(self):
        """Ana program döngüsü"""
        print(self.banner)
        
        print(f"🖥️  Sistem: {platform.system()}")
        print(f"⚡ GPU Modu: Maximum Performans")
        print(f"💻 CPU Thread Sayısı: {psutil.cpu_count(logical=True) * 4}")
        
        if not os.path.exists(self.target_rar):
            print(f"❌ Hata: {self.target_rar} dosyası bulunamadı!")
            sys.exit(1)
            
        print(f"📁 Hedef RAR dosyası: {self.target_rar}")
        
        try:
            min_length = int(input("🔢 Minimum şifre uzunluğu (varsayılan: 3): ") or "3")
            max_length = int(input("🔢 Maximum şifre uzunluğu (varsayılan: 20): ") or "20")
        except ValueError:
            print("❌ Hata: Lütfen geçerli bir sayı girin!")
            sys.exit(1)
        
        if min_length < 3 or max_length > 20 or max_length < min_length:
            print("❌ Hata: Şifre uzunluğu 3-20 arasında olmalıdır!")
            sys.exit(1)
            
        total_combinations = sum(len(self.chars)**i for i in range(min_length, max_length + 1))
        print(f"\n📊 Toplam deneme sayısı: {total_combinations:,}")
        estimated_time = total_combinations / (1000000 * self.gpu_info['multiprocessor_count'])  # Yaklaşık süre
        print(f"⏱️  Tahmini süre: {estimated_time:.1f} saat")
        confirm = input("Devam etmek istiyor musunuz? (e/h): ").lower()
        if confirm != 'e':
            print("İşlem iptal edildi.")
            sys.exit(0)
        
        print("\n🚀 Şifre kırma işlemi başlıyor...")
        print("🔤 Denenen karakterler:", self.chars)
        start_time = time.time()
        
        try:
            password = self.crack_rar(self.target_rar, min_length, max_length)
            
            end_time = time.time()
            duration = end_time - start_time
            
            if password:
                print(f"\n✅ Şifre bulundu: {password}")
            else:
                print("\n❌ Şifre bulunamadı!")
            
            hours = int(duration // 3600)
            minutes = int((duration % 3600) // 60)
            seconds = duration % 60
            
            print(f"⏱️  İşlem süresi: {hours} saat, {minutes} dakika, {seconds:.2f} saniye")
            
        except KeyboardInterrupt:
            print("\n\n🛑 Program kullanıcı tarafından durduruldu!")
        except Exception as e:
            print(f"\n❌ Beklenmeyen bir hata oluştu: {str(e)}")
        finally:
            self.thread_pool.shutdown(wait=False)
            cp.get_default_memory_pool().free_all_blocks()

if __name__ == "__main__":
    try:
        cracker = RARCracker()
        cracker.main()
    except Exception as e:
        print(f"❌ Kritik hata: {str(e)}")
    finally:
        cp.cuda.runtime.deviceReset() 