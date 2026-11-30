def _pick[T](cli_value: T | None, config_value: T) -> T:
    return cli_value if cli_value is not None else config_value