import ccxt
import pandas as pd
import time

def download_data(coin, timeframe, start_time='2017-08-01T00:00:00Z', end_time= '2025-04-11T00:00:00Z'):
    # Tạo đối tượng exchange cho sàn Binance
    exchange = ccxt.binance()

    # Xác định biểu đồ (symbol) bạn muốn lấy dữ liệu
    symbol = coin

    # Xác định khung thời gian (timeframe) là 1 giờ
    timeframe = timeframe

    # Khởi tạo DataFrame trống để lưu trữ dữ liệu
    df = pd.DataFrame()

    # Đặt thời gian bắt đầu và kết thúc cho khoảng dữ liệu bạn muốn lấy
    start_time = exchange.parse8601(start_time)  # Thời gian bắt đầu
    end_time = exchange.parse8601(end_time)    # Thời gian kết thúc

    # Thực hiện vòng lặp để lấy dữ liệu theo đợt
    while start_time < end_time:
    # Lấy dữ liệu lịch sử từ sàn giao dịch
        ohlcv = exchange.fetch_ohlcv(symbol, timeframe, since=start_time)

        # Kiểm tra xem có dữ liệu không
        if len(ohlcv) == 0:
            break

        # Chuyển đổi dữ liệu thành DataFrame
        new_df = pd.DataFrame(ohlcv, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])

        # Chuyển đổi timestamp thành ngày tháng
        new_df['timestamp'] = pd.to_datetime(new_df['timestamp'], unit='ms')

        # Thêm dữ liệu mới vào DataFrame chính
        df = pd.concat([df, new_df], ignore_index=True)

        # Cập nhật thời gian bắt đầu cho lần yêu cầu tiếp theo
        start_time = ohlcv[-1][0] + 1  # Cộng thêm 1 để tránh lấy dữ liệu trùng lặp

        # Nghỉ 1 giây để tránh bị chặn bởi giới hạn yêu cầu của API
        time.sleep(1)
    
    return df

def target_n(df, n= 5):
    name= 'close_after_' + str(n)
    df[name] = df['close'].shift(-n)
    df['target_' + str(n)] = (df[name]- df['close'])*100/ df['close']