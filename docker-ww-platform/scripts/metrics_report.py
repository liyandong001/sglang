# -- coding: utf-8 --**
import requests
import json
import os
import datetime
import time
import http.client

metrics_file = '/dockerdata/metrics_data.json'
time_interval = 10

def read_last_metrics():
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as json_file:
            return json.load(json_file)
    return {}


def fetch_metrics():
    port = os.getenv("PORT", 8021)
    url = f"http://localhost:{port}/metrics"
    response = requests.get(url)

    if response.status_code == 200:
        return response.text
    else:
        print(f"Error fetching metrics: {response.status_code}")
        return None


def parse_metrics(data):
    metrics = {}
    for line in data.splitlines():
        if not line.startswith('#') and line.strip():
            parts = line.split()
            if len(parts) >= 2:
                metric_name = parts[0].split('{')[0]
                metric_value = float(parts[1])
                metrics[metric_name] = metric_value

    # 记录当前解析时间戳
    metrics['timestamp'] = int(datetime.datetime.now().timestamp())
    return metrics


def write_metrics(metrics):
    try:
        with open(metrics_file, 'w') as json_file:
            json.dump(metrics, json_file, indent=4)
        return True
    except Exception as e:
        print(e)
        return False


def report_zhiyan_metrics(metrics: list):
    report_data = json.dumps(metrics)
    payload = json.dumps({
        "data_type": 5,
        "report_cnt": len(metrics),
        "app_mark": "10456_79595_triton-server",
        "sec_lvl_en_name": "default",
        "env": "prod",
        "report_data": report_data
    })
    headers = {'Content-Type': 'application/json'}

    try:
        conn = http.client.HTTPConnection("zhiyan.monitor.access.inner.woa.com", 8080)
        conn.request("POST", "/access_v1.http_service/HttpCurveReportRpc", payload, headers)
        res = conn.getresponse()
        if res.status != 200:
            print("HTTP error: {}, {}", res.status, res.reason)
            return
        response_data = res.read()
        response_json = json.loads(response_data.decode("utf-8"))
        if response_json.get("retcode") != 0:
            print("report Zhiyan metrics error: {}", response_json.get("retmsg"))
        print("zhiyan metrics {} report success, {}", payload, response_json)
    except json.JSONDecodeError as json_error:
        print("JSON decoding error: {}", str(json_error))
    except http.client.HTTPException as http_error:
        print("HTTP exception occurred: {}", str(http_error))
    except Exception as e:
        print("An unexpected error occurred: {}", str(e))


def build_zhiyan_metrics_data(metrics_name: str, cal_op: str, metrics_value) -> dict:
    model_name = os.getenv("TAIJI_SERVICE_NAME")
    return {
        "metrics": [
            {
                "metric": metrics_name,
                "cal_op": cal_op,
                "value": metrics_value
            }
        ],
        "tags": {
            "model_name": model_name,
        }
    }


def metrics_monitor():
    try:
        now = datetime.datetime.now()
        ts = now.strftime('%Y-%m-%d %H:%M:%S')
        print('metrics_monitor time :', ts)
        last_metrics = read_last_metrics()
        current_metrics_text = fetch_metrics()

        if current_metrics_text:
            current_metrics = parse_metrics(current_metrics_text)

            # 先写入当前metrics
            res = write_metrics(current_metrics)
            if not res:
                print("write metrics error")
                return

            # 如果当前时间戳与上次时间戳的差值大于time_interval的两倍，则不进行上报
            # 默认上次时间戳为当前时间戳，代表首次执行
            if current_metrics['timestamp'] - last_metrics.get('timestamp', int(datetime.datetime.now().timestamp())) > time_interval * 2:
                return

            differences = {}
            for key, current_value in current_metrics.items():
                last_value = last_metrics.get(key, 0.0)
                difference = current_value - last_value
                if difference < 0:
                    difference = 0
                differences[key] = {
                    "current_value": current_value,
                    "last_value": last_value,
                    "difference": difference
                }
            zhiyan_metrics_list = []
            zhiyan_metrics_list.append(build_zhiyan_metrics_data("nv_inference_count", "SUM",
                                                                 differences['sglang:num_requests_total'].get(
                                                                     'difference')))
            zhiyan_metrics_list.append(build_zhiyan_metrics_data("nv_inference_request_duration_us", "SUM",
                                                                 differences[
                                                                     'sglang:e2e_request_latency_seconds_sum'].get(
                                                                     'difference') * 1000 * 1000))

            zhiyan_metrics_list.append(
                build_zhiyan_metrics_data("input_len_totals", "SUM", differences['sglang:prompt_tokens_total'].get(
                    'difference')))
            zhiyan_metrics_list.append(
                build_zhiyan_metrics_data("output_len_totals", "SUM", differences['sglang:generation_tokens_total'].get(
                    'difference')))

            requests_total_diff = differences['sglang:num_requests_total'].get('difference')
            requests_total = differences['sglang:num_requests_total'].get('current_value')
            if requests_total_diff > 0:
                prompt_tokens_total = differences['sglang:prompt_tokens_total'].get('current_value')
                generation_tokens_total = differences['sglang:generation_tokens_total'].get('current_value')
                time_to_first_token_sum = differences['sglang:time_to_first_token_seconds_sum'].get('current_value')
                time_to_first_token_count = differences['sglang:time_to_first_token_seconds_count'].get('current_value')
                zhiyan_metrics_list.append(
                    build_zhiyan_metrics_data("input_avg_len", "SUM", int(prompt_tokens_total / requests_total)))
                zhiyan_metrics_list.append(
                    build_zhiyan_metrics_data("output_avg_len", "SUM",
                                              int(generation_tokens_total / requests_total)))
                zhiyan_metrics_list.append(build_zhiyan_metrics_data("time_to_first_token", "SUM",
                                                                     time_to_first_token_sum / time_to_first_token_count))
                zhiyan_metrics_list.append(build_zhiyan_metrics_data("gen_throughput", "SUM", int(
                    differences['sglang:gen_throughput'].get('current_value'))))
                zhiyan_metrics_list.append(build_zhiyan_metrics_data("num_running_reqs", "SUM", int(
                    differences['sglang:num_running_reqs'].get('current_value'))))
                zhiyan_metrics_list.append(build_zhiyan_metrics_data("cache_hit_rate", "SUM",
                                                                     differences['sglang:cache_hit_rate'].get(
                                                                         'current_value')))

            zhiyan_metrics_list.append(build_zhiyan_metrics_data("num_queue_reqs", "SUM", int(
                differences['sglang:num_queue_reqs'].get('current_value'))))
            zhiyan_metrics_list.append(build_zhiyan_metrics_data("serving_instance_ready", "SUM", 1))

            report_zhiyan_metrics(zhiyan_metrics_list)

        else:
            zhiyan_metrics_list = [build_zhiyan_metrics_data("serving_instance_ready", "SUM", 0)]
            report_zhiyan_metrics(zhiyan_metrics_list)
    except Exception as e:
        print(e)


def loop_monitor():
    while True:
        metrics_monitor()
        time.sleep(time_interval)


if __name__ == "__main__":
    loop_monitor()