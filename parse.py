def parser_add_main_args(parser):
    # setup and protocol
    parser.add_argument('--dataset', type=str, default='cora')
    parser.add_argument('--data_dir', type=str,
                        default='./data/')
    parser.add_argument('--device', type=int, default=1,
                        help='which gpu to use if any (default: 0)')
    parser.add_argument('--cpu', action='store_true')
    parser.add_argument('--seed', type=int, default=123)
    parser.add_argument('--runs', type=int, default=5,
                        help='number of distinct runs')
    parser.add_argument('--epochs', type=int, default=500)

    # model network
    parser.add_argument('--hidden_channels', type=int, default=128)
    parser.add_argument('--num_layers', type=int, default=2,
                        help='number of layers for deep methods')

    parser.add_argument('--backbone_type', type=str, default='gat', choices=['gcn', 'gat'])

    # NodeIGM specific arguments
    parser.add_argument('--env_weight', type=float, default=1.0,
                        help='weight for Environment Mixup loss')
    parser.add_argument('--standard_weight', type=float, default=10.0,
                        help='weight for standard loss in scheduled training')
    parser.add_argument('--degree_threshold', type=int, default=50,
                        help='degree threshold for high-degree node filtering')

    # training
    parser.add_argument('--weight_decay', type=float, default=0.0)
    parser.add_argument('--dropout', type=float, default=0.2)
    parser.add_argument('--lr', type=float, default=0.001)
    parser.add_argument('--use_bn', action='store_true', help='use batch norm')

    # display and utility
    parser.add_argument('--display_step', type=int,
                        default=1, help='how often to print')
    parser.add_argument('--store_result', action='store_true',
                        help='whether to store results')
    parser.add_argument('--combine_result', action='store_true',
                        help='whether to combine all the ood environments')
