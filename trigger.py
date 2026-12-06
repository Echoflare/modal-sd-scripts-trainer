import argparse

import modal

from src.config_loader import ConfigLoader


def main():
    parser = argparse.ArgumentParser(description="启动已部署的训练函数")
    parser.add_argument("--wait", action="store_true", help="等待训练结束并打印最终结果")
    args = parser.parse_args()

    config = ConfigLoader()
    app_name = config.app_config.get("app_name", "sd-scripts-trainer")
    function_name = config.app_config.get("function_name", "train")
    train_function = modal.Function.from_name(app_name, function_name)

    call = train_function.spawn()
    print(f"已提交: {call.object_id}")
    try:
        print(f"控制台: {call.get_dashboard_url()}")
    except Exception:
        pass
    print("查看日志: modal app list，然后 modal logs <app-id>")

    if args.wait:
        with modal.enable_output():
            result = call.get()
        print(result)


if __name__ == "__main__":
    main()
