import argparse
from .contract import prepare
from .runtime import load, preflight, run
from main.implementation.runtime import json_value
import json


def main():
    parser = argparse.ArgumentParser(description='Three-table Instacart PrivPetal synthesis')
    commands = parser.add_subparsers(dest='command', required=True)
    prep = commands.add_parser('prepare', help='trusted public benchmark preparation')
    prep.add_argument('source')
    prep.add_argument('output')
    prep.add_argument('--users', type=int)
    prep.add_argument('--clients', type=int, default=2)
    prep.add_argument('--orders-cap', type=int, default=30,
                      help='retain at most N latest observed orders per user')
    prep.add_argument('--order-history',
                      help='raw orders.csv containing order_id, user_id, order_number')
    prep.add_argument('--items-cap', type=int, default=20)
    prep.add_argument('--seed', type=int, default=7)
    for name in ('preflight', 'run'):
        command = commands.add_parser(name)
        command.add_argument('config')
    args = parser.parse_args()
    if args.command == 'prepare':
        result = str(prepare(args.source, args.output, users=args.users, clients=args.clients,
                            orders_cap=args.orders_cap, items_cap=args.items_cap, seed=args.seed,
                            order_history=args.order_history))
    elif args.command == 'preflight':
        _, schema, configs, _, _ = load(args.config)
        result = preflight(configs, schema)
    else:
        result = run(args.config)
    print(json.dumps(json_value(result), indent=2))


if __name__ == '__main__':
    main()